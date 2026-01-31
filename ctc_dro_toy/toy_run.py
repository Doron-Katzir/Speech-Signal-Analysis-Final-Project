import os
import tempfile
import torch

from ctc_dro import DROCTCLoss


def write_lines(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(ln + "\n")


def main():
    torch.manual_seed(0)

    # --- Create a tiny fake "kaldi-style" metadata folder ---
    # CTC-DRO implementation expects files like utt2category and category2numbatches.
    utt_ids = ["utt1", "utt2", "utt3", "utt4"]
    utt2cat = {
        "utt1": "A",
        "utt2": "A",
        "utt3": "B",
        "utt4": "B",
    }

    with tempfile.TemporaryDirectory() as dtrain, tempfile.TemporaryDirectory() as dvalid:
        write_lines(os.path.join(dtrain, "utt2category"),
                    [f"{u} {utt2cat[u]}" for u in utt_ids])
        write_lines(os.path.join(dvalid, "utt2category"),
                    [f"{u} {utt2cat[u]}" for u in utt_ids])

        # For the toy we say "each category has 1 batch"
        write_lines(os.path.join(dtrain, "category2numbatches"), ["A 1", "B 1"])
        write_lines(os.path.join(dvalid, "category2numbatches"), ["A 1", "B 1"])

        # --- Instantiate the GitHub loss ---
        loss_fn = DROCTCLoss(
            blank=0,
            zero_infinity=True,
            dro_group_count=2,
            dro_step_size=1e-3,
            dro_q_epsilon=1e-10,
            smoothing=0.1,
        )
        loss_fn.init_weights(train_file=dtrain, valid_file=dvalid)

        # --- Make fake CTC inputs ---
        # log_probs: (T, N, C)
        C = 5   # vocab size (0 is blank)
        T = 12  # time steps
        N = 2   # batch size

        def make_batch(harder=False):
            logits = torch.randn(N, T, C)
            log_probs = torch.log_softmax(logits, dim=-1)

            # Two targets, stored separately (not concatenated)
            targets_list = [
                torch.tensor([1, 2, 3], dtype=torch.long),
                torch.tensor([1, 3], dtype=torch.long),
            ]
            target_lengths = torch.tensor([len(t) for t in targets_list], dtype=torch.long)

            # Pad to (N, Smax)
            Smax = max(target_lengths).item()
            targets_padded = torch.full((N, Smax), fill_value=0, dtype=torch.long)
            for i, t in enumerate(targets_list):
                targets_padded[i, :len(t)] = t

            input_lengths = torch.tensor([T, T], dtype=torch.long)
            return log_probs, targets_padded, input_lengths, target_lengths

        # --- Run a few steps, alternating groups ---
        batches = [
            ["utt1", "utt2"],  # group A
            ["utt3", "utt4"],  # group B (we'll make this harder)
        ]

        for step in range(8):
            is_B = (step % 2 == 1)
            utt_batch = batches[1] if is_B else batches[0]

            log_probs, targets, in_lens, tgt_lens = make_batch(harder=is_B)

            # forward signature includes utt ids so it can look up group membership
            loss = loss_fn(log_probs, targets, in_lens, tgt_lens, utt_batch)
            q = loss_fn.dro_q.detach().cpu().tolist()
            print(
                f"step={step:02d} group={'B' if is_B else 'A'} "
                f"loss_mean={loss.mean().item():.4f} q={q}"
            )
            print(
                f"step={step:02d} group={'B' if is_B else 'A'} "
                f"loss_mean={loss.mean().item():.4f} loss_vec={loss.detach().cpu().tolist()}"
            )

        print("\nExpected behavior:")
        print("- Group B batches tend to have higher loss.")
        print("- DRO-CTC should gradually put more weight on the higher-loss group (B).")
        print("- Smoothing prevents weight from exploding instantly.")


if __name__ == "__main__":
    main()