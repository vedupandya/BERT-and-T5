import os
import json

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt', quiet=True)
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

# Special token used as the decoder BOS token
BOS_TOKEN = "<extra_id_0>"


def get_schema_prefix(data_folder):
    with open(os.path.join(data_folder, 'flight_database.schema')) as f:
        schema = json.load(f)

    tables = ' | '.join(schema['ents'].keys())
    return "translate English to SQL: tables: " + tables + " | question: "


class T5Dataset(Dataset):

    def __init__(self, data_folder, split, tokenizer_name):
        '''
        Dataset for T5 text-to-SQL.

        Uses tokenizer_name for both encoder and decoder.
        The decoder receives <extra_id_0> as the BOS token.
        On the test split, no target SQL queries are available.
        bos_id is cached here so get_dataloader does not need to reload the tokenizer.
        '''
        self.split = split
        tokenizer = T5TokenizerFast.from_pretrained(tokenizer_name)
        self.bos_id = tokenizer.convert_tokens_to_ids(BOS_TOKEN)
        self.encoder_ids, self.decoder_ids = self.process_data(data_folder, split, tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        nl_path  = os.path.join(data_folder, f'{split}.nl')
        sql_path = os.path.join(data_folder, f'{split}.sql')

        nl_lines = load_lines(nl_path)

        prefix = get_schema_prefix('data')
        encoder_ids = [
            torch.tensor(tokenizer.encode(prefix + nl, add_special_tokens=True), dtype=torch.long)
            for nl in nl_lines
        ]

        if split == 'test':
            decoder_ids = [None] * len(encoder_ids)
        else:
            sql_lines = load_lines(sql_path)
            bos_id = tokenizer.convert_tokens_to_ids(BOS_TOKEN)

            decoder_ids = []
            for sql in sql_lines:
                sql_tok = tokenizer.encode(sql, add_special_tokens=True)  # ends with </s>
                # Prepend BOS; the decoder sees [BOS, tok1, tok2, ..., EOS]
                full = [bos_id] + sql_tok
                decoder_ids.append(torch.tensor(full, dtype=torch.long))

        return encoder_ids, decoder_ids

    def __len__(self):
        return len(self.encoder_ids)

    def __getitem__(self, idx):
        return self.encoder_ids[idx], self.decoder_ids[idx]


def normal_collate_fn(batch):
    '''
    Dynamic padding for train / dev splits.

    Returns:
        encoder_ids            : BxT  – encoder input ids
        encoder_mask           : BxT  – 1 for real tokens, 0 for padding
        decoder_inputs         : BxT' – decoder input  (BOS + SQL tokens, last token dropped)
        decoder_targets        : BxT' – decoder targets (SQL tokens + EOS, first token dropped)
        initial_decoder_inputs : Bx1  – the very first BOS token for each example (used in eval)
    '''
    enc_list, dec_list = zip(*batch)

    # --- Encoder ---
    encoder_ids  = pad_sequence(enc_list, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()

    # --- Decoder ---
    # dec_list[i] = [BOS, tok1, ..., tokN, EOS]
    # decoder_inputs  = [BOS, tok1, ..., tokN]
    # decoder_targets = [tok1, ..., tokN, EOS]
    dec_inputs  = [d[:-1] for d in dec_list]
    dec_targets = [d[1:]  for d in dec_list]

    decoder_inputs  = pad_sequence(dec_inputs,  batch_first=True, padding_value=PAD_IDX)
    decoder_targets = pad_sequence(dec_targets, batch_first=True, padding_value=PAD_IDX)

    # initial BOS token: shape (B, 1)
    initial_decoder_inputs = decoder_inputs[:, :1]

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs


def make_test_collate_fn(bos_id):
    '''
    Returns a test collate_fn closed over the correct bos_id.
    Avoids re-instantiating the tokenizer on every batch.
    '''
    def test_collate_fn(batch):
        '''
        Dynamic padding for the test split (no targets).

        Returns:
            encoder_ids            : BxT
            encoder_mask           : BxT
            initial_decoder_inputs : Bx1
        '''
        enc_list, _ = zip(*batch)

        encoder_ids  = pad_sequence(enc_list, batch_first=True, padding_value=PAD_IDX)
        encoder_mask = (encoder_ids != PAD_IDX).long()

        initial_decoder_inputs = torch.full((len(enc_list), 1), bos_id, dtype=torch.long)
        return encoder_ids, encoder_mask, initial_decoder_inputs

    return test_collate_fn


def get_dataloader(batch_size, split, tokenizer_name):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split, tokenizer_name)
    shuffle = split == "train"

    if split == 'test':
        collate_fn = make_test_collate_fn(dset.bos_id)  # reuse bos_id cached on dataset
    else:
        collate_fn = normal_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader


def load_t5_data(batch_size, test_batch_size, args):
    tokenizer_name = args.tokenizer_name
    train_loader = get_dataloader(batch_size,      "train", tokenizer_name)
    dev_loader   = get_dataloader(test_batch_size, "dev",   tokenizer_name)
    test_loader  = get_dataloader(test_batch_size, "test",  tokenizer_name)
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines


def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, 'train.nl'))
    train_y = load_lines(os.path.join(data_folder, 'train.sql'))
    dev_x   = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_y   = load_lines(os.path.join(data_folder, 'dev.sql'))
    test_x  = load_lines(os.path.join(data_folder, 'test.nl'))
    return train_x, train_y, dev_x, dev_y, test_x