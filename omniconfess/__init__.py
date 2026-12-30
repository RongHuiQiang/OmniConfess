def main(argv=None):
    from .cli import main as run
    return run(argv)

__version__ = "1.0.0"
__url__ = "https://github.com/RongHuiQiang/OmniConfess"

__all__ = ["main", "__version__"]
