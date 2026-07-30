import fire
from src.cli import RagCli


def main() -> None:
    fire.Fire(RagCli)


if __name__ == "__main__":
    main()
