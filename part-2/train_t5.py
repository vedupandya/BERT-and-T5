import os
import argparse
import time
import sqlite3
from tqdm import tqdm

import torch
import wandb

from t5_utils import (
    initialize_model, initialize_optimizer_and_scheduler,
    reinitialize_scheduler, restore_optimizer_and_scheduler,
    save_model, load_model_from_checkpoint, setup_wandb,
)
from transformers import GenerationConfig, T5TokenizerFast
from load_data import load_t5_data
from utils import compute_metrics, save_queries_and_records, set_random_seeds

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0
BOS_TOKEN = "<extra_id_0>"

# NOTE: BOS_TOKEN must exist in whatever tokenizer you use.
# For the custom tokenizer, ensure "<extra_id_0>" is in its special_tokens.


def get_tokenizer(args):
    '''Single place to load the tokenizer — respects --tokenizer_name everywhere.'''
    return T5TokenizerFast.from_pretrained(args.tokenizer_name)


# ---------------------------------------------------------------------------
# Sanitization
# ---------------------------------------------------------------------------

def sanitize_queries(sql_list, db_path='data/flight_database.db', timeout=8.0):
    """
    Test queries locally with a strict timeout.
    Replaces Cartesian explosions with a harmless dummy query.
    """
    sanitized = []
    dummy_query = "SELECT * FROM flights LIMIT 0"

    for query in sql_list:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        start_time = time.time()

        def progress_handler():
            if time.time() - start_time > timeout:
                return 1
            return 0

        conn.set_progress_handler(progress_handler, 5000)

        try:
            cursor.execute(query)
            cursor.fetchmany(10)
            sanitized.append(query)
        except Exception:
            sanitized.append(dummy_query)
        finally:
            conn.close()

    return sanitized


# ---------------------------------------------------------------------------
# Eval-only entry point
# ---------------------------------------------------------------------------

def run_eval_from_checkpoint(args):
    """
    Loads the best checkpoint and evaluates it on the Dev and Test sets.
    """
    print("Loading tokenizer and data...")
    tokenizer    = get_tokenizer(args)
    eos_token_id = tokenizer.eos_token_id

    _, dev_loader, test_loader = load_t5_data(args.batch_size, args.batch_size, args)

    print("\nLoading model from checkpoint...")
    model, extra = load_model_from_checkpoint(args, best=True)
    model.eval()

    model_type = 'ft' if args.finetune else 'scr'
    os.makedirs('results', exist_ok=True)
    os.makedirs('records', exist_ok=True)

    # ---------------------------------------------------------
    # Evaluate on DEV Set
    # ---------------------------------------------------------
    print("\n" + "="*40)
    print("Evaluating on DEV Set...")
    print("="*40)

    gt_sql_path       = os.path.join('data', 'dev.sql')
    gt_record_path    = os.path.join('records', 'ground_truth_dev.pkl')
    model_sql_path    = os.path.join('results',  f't5_{model_type}_{args.experiment_name}_dev_e.sql')
    model_record_path = os.path.join('records',  f't5_{model_type}_{args.experiment_name}_dev_e.pkl')

    gt_record_path_arg = gt_record_path if os.path.exists(gt_record_path) else None

    with torch.no_grad():
        dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(
            args, model, dev_loader, tokenizer, eos_token_id,
            gt_sql_path, model_sql_path, gt_record_path_arg, model_record_path
        )

    print(f"Dev Results (Epoch {extra['start_epoch'] - 1}):")
    print(f"  Record F1: {dev_record_f1:.4f}")
    print(f"  Query EM:  {dev_sql_em:.4f}")
    print(f"  Error Rate:{dev_error_rate*100:.1f}%")

    # ---------------------------------------------------------
    # Generate for TEST Set
    # ---------------------------------------------------------
    print("\n" + "="*40)
    print("Generating queries for TEST Set...")
    print("="*40)

    model_sql_path    = os.path.join('results', f't5_{model_type}_{args.experiment_name}_test.sql')
    model_record_path = os.path.join('records', f't5_{model_type}_{args.experiment_name}_test.pkl')
    test_inference(args, model, test_loader, tokenizer, model_sql_path, model_record_path)
    print(f"\n=== Test inference complete ===")
    print(f"  SQL   → {model_sql_path}")
    print(f"  Records → {model_record_path}")


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model
    parser.add_argument('--finetune', action='store_true',
                        help="Finetune from pretrained weights; if not set, train from scratch")
    parser.add_argument('--tokenizer_name', type=str, default='google-t5/t5-small',
                        help="Tokenizer to use everywhere (data loading, decoding). "
                             "Default: google-t5/t5-small. Pass a local path for a custom tokenizer.")

    # Resume / extend
    parser.add_argument('--resume', action='store_true',
                        help="Resume training from the latest checkpoint of --experiment_name. "
                             "Restores model, optimizer, and scheduler exactly as-is. "
                             "Use when training was interrupted mid-run.")
    parser.add_argument('--extend', action='store_true',
                        help="Extend a completed run. Loads best checkpoint from --resume_from "
                             "(or --experiment_name if not set). Restores model weights and "
                             "optimizer momentum, but reinitializes the scheduler fresh over "
                             "the remaining epochs. Resets patience counter.")
    parser.add_argument('--resume_from', type=str, default=None,
                        help="Name of the experiment to load the best checkpoint from when using "
                             "--extend. If not set, --experiment_name is used. "
                             "Results are always saved under --experiment_name.")

    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"])
    parser.add_argument('--learning_rate', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-2)

    parser.add_argument('--scheduler_type', type=str, default="linear",
                        choices=["none", "cosine", "linear"])
    parser.add_argument('--num_warmup_epochs', type=int, default=1)
    parser.add_argument('--max_n_epochs', type=int, default=20)
    parser.add_argument('--patience_epochs', type=int, default=None,
                        help="Early stopping patience in epochs")

    # Generation
    parser.add_argument('--num_beams', type=int, default=4,
                        help="Beam size for decoding during evaluation")
    parser.add_argument('--max_new_tokens', type=int, default=256,
                        help="Max tokens to generate during decoding")

    # Logging
    parser.add_argument('--no_wandb', action='store_true', default=False,
                        help="Disable Weights & Biases logging (W&B is on by default)")
    parser.add_argument('--experiment_name', type=str, default='experiment')

    # Data
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=8)

    # Eval frequency
    parser.add_argument('--eval_every', type=int, default=2,
                        help="Run full dev-set evaluation every N epochs")
    parser.add_argument('--sanitize', action='store_true', default=False)
    parser.add_argument('--eval_only', action='store_true', default=False)

    args = parser.parse_args()
    args.use_wandb = not args.no_wandb  # derived flag for convenience
    return args


# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------

def decode_batch(model, encoder_ids, encoder_mask,
                 num_beams, max_new_tokens, eos_token_id, pad_token_id):
    '''
    Run beam-search / greedy decoding for one batch.
    Returns tensor of decoded token id sequences.
    '''
    gen_cfg = GenerationConfig(
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        early_stopping=True,
    )
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=encoder_ids,
            attention_mask=encoder_mask,
            generation_config=gen_cfg,
        )
    return output_ids


def ids_to_sql(tokenizer, output_ids):
    '''Decode a batch of token-id tensors → list of SQL strings.'''
    sqls = []
    for ids in output_ids:
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        sqls.append(text)
    return sqls


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args, model, train_loader, dev_loader, optimizer, scheduler, start_epoch=0,
          initial_best_f1=-1, reset_patience=False):
    tokenizer    = get_tokenizer(args)
    eos_token_id = tokenizer.eos_token_id

    best_f1 = initial_best_f1
    epochs_since_improvement = 0

    model_type     = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    gt_sql_path    = os.path.join('data', 'dev.sql')
    gt_record_path = os.path.join('records', 'dev_gt_records.pkl')

    os.makedirs('results', exist_ok=True)
    os.makedirs('records', exist_ok=True)

    model_sql_path    = os.path.join('results', f't5_{model_type}_{args.experiment_name}_dev.sql')
    model_record_path = os.path.join('records', f't5_{model_type}_{args.experiment_name}_dev.pkl')

    for epoch in range(start_epoch, args.max_n_epochs):
        eval_loss, record_f1, record_em, sql_em, error_rate = 0.0, best_f1, 0.0, 0.0, 0.0

        # ---- Train ----
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss = {tr_loss:.4f}")

        # ---- Evaluate ----
        do_eval = (epoch + 1) % args.eval_every == 0
        if do_eval:
            eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(
                args, model, dev_loader, tokenizer, eos_token_id,
                gt_sql_path, model_sql_path, gt_record_path, model_record_path
            )
            print(f"Epoch {epoch}: Dev loss={eval_loss:.4f}  F1={record_f1:.4f}"
                  f"  RecEM={record_em:.4f}  SqlEM={sql_em:.4f}"
                  f"  ErrRate={error_rate*100:.1f}%")

        # ---- W&B ----
        if args.use_wandb:
            log_dict = {'train/loss': tr_loss}
            if do_eval:
                log_dict.update({
                    'dev/loss':       eval_loss,
                    'dev/record_f1':  record_f1,
                    'dev/record_em':  record_em,
                    'dev/sql_em':     sql_em,
                    'dev/error_rate': error_rate,
                })
            wandb.log(log_dict, step=epoch, commit=True)

        # ---- Checkpoint & early stopping ----
        if do_eval:
            is_best = record_f1 > best_f1
            if is_best:
                best_f1 = record_f1
                epochs_since_improvement = 0
            else:
                epochs_since_improvement += 1
        else:
            is_best = False

        # Always save latest
        save_model(checkpoint_dir, model, optimizer, scheduler, epoch, best_f1, best=False)

        if epoch % 5 == 0:
            checkpoint_name = f"model_{args.experiment_name}_epoch_{epoch}.pt"
            checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  -> Saved intermediate checkpoint: {checkpoint_name}")

        if is_best:
            save_model(checkpoint_dir, model, optimizer, scheduler, epoch, best_f1, best=True)

        if args.patience_epochs is not None and epochs_since_improvement >= args.patience_epochs:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.patience_epochs} epochs)")
            break

    print(f"Training finished. Best dev F1 = {best_f1:.4f}")


def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss   = 0.0
    total_tokens = 0

    # decoder_inputs and initial_decoder_inputs are unused:
    # HuggingFace shifts labels internally, so we only need decoder_targets
    for encoder_input, encoder_mask, _, decoder_targets, _ in tqdm(train_loader, desc="  train"):
        optimizer.zero_grad()

        encoder_input   = encoder_input.to(DEVICE)
        encoder_mask    = encoder_mask.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        labels = decoder_targets.clone()
        labels[labels == PAD_IDX] = -100

        outputs = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            labels=labels
        )

        loss = outputs.loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        with torch.no_grad():
            num_tokens    = (labels != -100).sum().item()
            total_loss   += loss.item() * num_tokens
            total_tokens += num_tokens

    return total_loss / max(total_tokens, 1)


def eval_epoch(args, model, dev_loader, tokenizer, eos_token_id,
               gt_sql_path, model_sql_path, gt_record_path, model_record_path):
    model.eval()

    total_loss   = 0.0
    total_tokens = 0
    all_sql      = []

    for encoder_input, encoder_mask, _, decoder_targets, _ in tqdm(dev_loader, desc="  eval"):
        encoder_input   = encoder_input.to(DEVICE)
        encoder_mask    = encoder_mask.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        with torch.no_grad():
            labels = decoder_targets.clone()
            labels[labels == PAD_IDX] = -100

            outputs = model(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                labels=labels
            )
            loss = outputs.loss

            num_tokens    = (labels != -100).sum().item()
            total_loss   += loss.item() * num_tokens
            total_tokens += num_tokens

            output_ids = decode_batch(
                model, encoder_input, encoder_mask,
                args.num_beams, args.max_new_tokens, eos_token_id, tokenizer.pad_token_id
            )
            all_sql.extend(ids_to_sql(tokenizer, output_ids))

    eval_loss = total_loss / max(total_tokens, 1)

    if args.sanitize:
        print("  Sanitizing eval queries to protect db from crashing...")
        all_sql = sanitize_queries(all_sql)

    save_queries_and_records(all_sql, model_sql_path, model_record_path)

    gt_record_path_arg = gt_record_path if os.path.exists(gt_record_path) else None
    sql_em, record_em, record_f1, error_msgs = compute_metrics(
        gt_sql_path, model_sql_path, gt_record_path_arg, model_record_path
    )

    error_rate = sum(1 for e in error_msgs if e) / max(len(error_msgs), 1)
    return eval_loss, record_f1, record_em, sql_em, error_rate


def test_inference(args, model, test_loader, tokenizer, model_sql_path, model_record_path):
    '''Generate SQL for the test set and save outputs.'''
    eos_token_id = tokenizer.eos_token_id
    model.eval()
    all_sql = []

    for encoder_input, encoder_mask, _ in tqdm(test_loader, desc="  test inference"):
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask  = encoder_mask.to(DEVICE)

        with torch.no_grad():
            output_ids = decode_batch(
                model, encoder_input, encoder_mask,
                args.num_beams, args.max_new_tokens, eos_token_id, tokenizer.pad_token_id
            )
        all_sql.extend(ids_to_sql(tokenizer, output_ids))

    if args.sanitize:
        print("\nSanitizing outputs to prevent explosion")
        all_sql = sanitize_queries(all_sql)

    save_queries_and_records(all_sql, model_sql_path, model_record_path)
    print(f"  Test inference complete → {model_sql_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = get_args()
    set_random_seeds(42)

    if args.use_wandb:
        setup_wandb(args)

    if args.eval_only:
        run_eval_from_checkpoint(args)
    else:

        train_loader, dev_loader, test_loader = load_t5_data(args.batch_size, args.test_batch_size, args)

        model_type = 'ft' if args.finetune else 'scr'

        # ------------------------------------------------------------------
        # Resume / extend logic
        # ------------------------------------------------------------------
        if args.resume or args.extend:
            if args.extend:
                # Load best checkpoint from resume_from (or current experiment if not set).
                # Temporarily swap experiment_name so load_model_from_checkpoint
                # finds the right directory, then restore it.
                source_name = args.resume_from or args.experiment_name
                if source_name != args.experiment_name:
                    print(f"  [extend] Loading best checkpoint from '{source_name}' "
                          f"→ saving under '{args.experiment_name}'")
                original_name        = args.experiment_name
                args.experiment_name = source_name
                model, extra         = load_model_from_checkpoint(args, best=True)
                args.experiment_name = original_name
            else:
                # True resume: load latest checkpoint of current experiment
                model, extra = load_model_from_checkpoint(args, best=False)

            optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))
            start_epoch = extra['start_epoch']
            init_best   = extra['best_f1']

            if args.extend:
                # Restore model weights + optimizer momentum only.
                # Do NOT restore the scheduler — it ran to completion (LR~0).
                # Reinitialize fresh over the remaining epochs instead.
                restore_optimizer_and_scheduler(args, optimizer, None, extra)
                scheduler = reinitialize_scheduler(args, optimizer, len(train_loader), start_epoch)
                reset_patience = True
                print(f"  [extend] Scheduler reinitialized over "
                      f"{args.max_n_epochs - start_epoch} remaining epochs")
            else:
                # Training was interrupted: restore everything as-is
                restore_optimizer_and_scheduler(args, optimizer, scheduler, extra)
                reset_patience = False

            # Move optimizer states to correct device
            # (fixes a common bug where state_dict tensors load onto CPU)
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(DEVICE)

            print(f"LR after restore: {optimizer.param_groups[0]['lr']:.2e}")
        else:
            model        = initialize_model(args)
            optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))
            start_epoch    = 0
            init_best      = -1
            reset_patience = False

        # ------------------------------------------------------------------
        # Train
        # ------------------------------------------------------------------
        train(args, model, train_loader, dev_loader, optimizer, scheduler,
              start_epoch=start_epoch, initial_best_f1=init_best, reset_patience=reset_patience)

        # ------------------------------------------------------------------
        # Final evaluation with best checkpoint
        # ------------------------------------------------------------------
        model, _ = load_model_from_checkpoint(args, best=True)
        model.eval()

        tokenizer    = get_tokenizer(args)
        eos_token_id = tokenizer.eos_token_id

        os.makedirs('results', exist_ok=True)
        os.makedirs('records', exist_ok=True)

        # Dev set
        gt_sql_path       = os.path.join('data', 'dev.sql')
        gt_record_path    = os.path.join('records', 'ground_truth_dev.pkl')
        model_sql_path    = os.path.join('results',  f't5_{model_type}_{args.experiment_name}_dev.sql')
        model_record_path = os.path.join('records',  f't5_{model_type}_{args.experiment_name}_dev.pkl')

        gt_record_path_arg = gt_record_path if os.path.exists(gt_record_path) else None
        dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(
            args, model, dev_loader, tokenizer, eos_token_id,
            gt_sql_path, model_sql_path, gt_record_path_arg, model_record_path
        )
        print(f"\n=== Dev set (best checkpoint) ===")
        print(f"  Loss={dev_loss:.4f}  F1={dev_record_f1:.4f}  RecEM={dev_record_em:.4f}  SqlEM={dev_sql_em:.4f}")
        print(f"  Error rate: {dev_error_rate*100:.1f}%")

        # Test set
        model_sql_path    = os.path.join('results', f't5_{model_type}_{args.experiment_name}_test.sql')
        model_record_path = os.path.join('records', f't5_{model_type}_{args.experiment_name}_test.pkl')
        test_inference(args, model, test_loader, tokenizer, model_sql_path, model_record_path)
        print(f"\n=== Test inference complete ===")
        print(f"  SQL   → {model_sql_path}")
        print(f"  Records → {model_record_path}")

    if args.use_wandb:
        wandb.finish()

    os._exit(0)


if __name__ == "__main__":
    main()