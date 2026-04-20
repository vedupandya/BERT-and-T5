import os

import torch

import transformers
from transformers import T5ForConditionalGeneration, T5Config, T5TokenizerFast
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
import wandb

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def setup_wandb(args):
    wandb.init(
        project="t5-text-to-sql",
        name=args.experiment_name,
        resume="allow",
        config=vars(args),
    )


def initialize_model(args):
    '''
    Initialize a T5-small model either by loading pretrained weights (finetune)
    or from a randomly initialized config (from scratch).

    decoder_start_token_id is left as T5's default (pad=0) when using the
    standard T5 tokenizer. Only vocab_size and decoder_start_token_id are
    overridden when using a custom tokenizer, where the vocab size differs
    from T5's default 32128.
    '''
    using_custom_tokenizer = args.tokenizer_name != 'google-t5/t5-small'

    if args.finetune:
        model = T5ForConditionalGeneration.from_pretrained('google-t5/t5-small')
    else:
        config = T5Config.from_pretrained('google-t5/t5-small')
        config.dropout = 0.2

        if using_custom_tokenizer:
            tokenizer = T5TokenizerFast.from_pretrained(args.tokenizer_name)
            config.vocab_size = tokenizer.vocab_size
            config.decoder_start_token_id = tokenizer.pad_token_id  # pad=0 by convention

        model = T5ForConditionalGeneration(config)

    model = model.to(DEVICE)
    return model


def mkdir(dirpath):
    if not os.path.exists(dirpath):
        try:
            os.makedirs(dirpath)
        except FileExistsError:
            pass


def save_model(checkpoint_dir, model, optimizer, scheduler, epoch, best_f1, best=False):
    '''
    Save model checkpoint including optimizer/scheduler state so training
    can be resumed from any saved point.

    Saves two kinds of files:
        best=True  → checkpoint_dir/best_model.pt   (best dev-F1 checkpoint)
        best=False → checkpoint_dir/latest_model.pt (always up-to-date)
    '''
    mkdir(checkpoint_dir)

    payload = {
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'epoch':                epoch,
        'best_f1':              best_f1,
    }

    if best:
        tmp_path   = os.path.join(checkpoint_dir, 'best_model_tmp.pt')
        final_path = os.path.join(checkpoint_dir, 'best_model.pt')
        torch.save(payload, tmp_path)
        os.replace(tmp_path, final_path)  # atomic on linux — never partially written
    else:
        final_path = os.path.join(checkpoint_dir, 'latest_model.pt')
        torch.save(payload, final_path)

    print(f"  [checkpoint] Saved {'best' if best else 'latest'} model → {final_path}")


def load_model_from_checkpoint(args, best=True):
    '''
    Load model (and optionally optimizer/scheduler) from a checkpoint.

    Returns:
        model  – model with loaded weights, on DEVICE
        extra  – dict with keys: optimizer_state, scheduler_state,
                 start_epoch, best_f1  (all None/0/-1 if checkpoint not found)
    '''
    model = initialize_model(args)

    model_type     = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    fname          = 'best_model.pt' if best else 'latest_model.pt'
    path           = os.path.join(checkpoint_dir, fname)

    extra = dict(optimizer_state=None, scheduler_state=None, start_epoch=0, best_f1=-1)

    if os.path.exists(path):
        print(f"  [checkpoint] Loading {'best' if best else 'latest'} checkpoint from {path}")
        ckpt = torch.load(path, map_location=DEVICE)
        model.load_state_dict(ckpt['model_state_dict'])
        extra['optimizer_state'] = ckpt.get('optimizer_state_dict')
        extra['scheduler_state'] = ckpt.get('scheduler_state_dict')
        extra['start_epoch']     = ckpt.get('epoch', 0) + 1
        extra['best_f1']         = ckpt.get('best_f1', -1)
        print(f"  [checkpoint] Resuming from epoch {extra['start_epoch']}  best_f1={extra['best_f1']:.4f}")
    else:
        print(f"  [checkpoint] No checkpoint found at {path} — starting fresh")

    return model, extra


def initialize_optimizer_and_scheduler(args, model, epoch_length):
    optimizer = initialize_optimizer(args, model)
    scheduler = initialize_scheduler(args, optimizer, epoch_length)
    return optimizer, scheduler


def reinitialize_scheduler(args, optimizer, epoch_length, start_epoch):
    '''
    Used by --extend: builds a fresh scheduler over the remaining epochs only,
    so the LR starts from args.learning_rate again rather than resuming at ~0
    (which is where a completed cosine/linear schedule leaves off).
    '''
    remaining_epochs   = args.max_n_epochs - start_epoch
    num_training_steps = epoch_length * remaining_epochs
    num_warmup_steps   = epoch_length * args.num_warmup_epochs

    if args.scheduler_type == "none":
        return None
    elif args.scheduler_type == "cosine":
        return transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    elif args.scheduler_type == "linear":
        return transformers.get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    else:
        raise NotImplementedError(f"Unknown scheduler: {args.scheduler_type}")


def restore_optimizer_and_scheduler(args, optimizer, scheduler, extra):
    '''
    Restore optimizer/scheduler states from a checkpoint extra dict.
    Call this after initialize_optimizer_and_scheduler.
    Pass scheduler=None to skip restoring scheduler state (used by --extend).
    '''
    if extra['optimizer_state'] is not None:
        optimizer.load_state_dict(extra['optimizer_state'])
        print("  [checkpoint] Optimizer state restored")
        print("LR: ", optimizer.param_groups[0]['lr'])
    if scheduler is not None and extra['scheduler_state'] is not None:
        scheduler.load_state_dict(extra['scheduler_state'])
        print("  [checkpoint] Scheduler state restored")


def initialize_optimizer(args, model):
    decay_parameters = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters() if (n in decay_parameters and p.requires_grad)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if (n not in decay_parameters and p.requires_grad)
            ],
            "weight_decay": 0.0,
        },
    ]

    if args.optimizer_type == "AdamW":
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters, lr=args.learning_rate, eps=1e-8, betas=(0.9, 0.999)
        )
    else:
        raise NotImplementedError(f"Unknown optimizer: {args.optimizer_type}")

    return optimizer


def initialize_scheduler(args, optimizer, epoch_length):
    num_training_steps = epoch_length * args.max_n_epochs
    num_warmup_steps   = epoch_length * args.num_warmup_epochs

    if args.scheduler_type == "none":
        return None
    elif args.scheduler_type == "cosine":
        return transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    elif args.scheduler_type == "linear":
        return transformers.get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    else:
        raise NotImplementedError(f"Unknown scheduler: {args.scheduler_type}")


def get_parameter_names(model, forbidden_layer_types):
    result = []
    for name, child in model.named_children():
        result += [
            f"{name}.{n}"
            for n in get_parameter_names(child, forbidden_layer_types)
            if not isinstance(child, tuple(forbidden_layer_types))
        ]
    result += list(model._parameters.keys())
    return result