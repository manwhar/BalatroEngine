"""Top-level CLI entrypoint for `python -m training.critic_warmup --weights <path.pt>`."""

from .reinforcement.critic_warmup import main

if __name__ == "__main__":
    main()
