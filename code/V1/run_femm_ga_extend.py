"""Extend the GA + NGNet V1 run from an existing checkpoint."""

from run_femm_ga import main


if __name__ == '__main__':
    raise SystemExit(main(extend_checkpoint=True))
