foreach ($seed in 0..4) {
    foreach ($bands in "all", "rgb") {
        uv run python scripts/train_reference.py --bands $bands --seed $seed
    }
}