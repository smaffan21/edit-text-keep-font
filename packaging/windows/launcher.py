"""Entry point of the one-click Windows app."""
import sys
import traceback


def run():
    try:
        from edit_text_keep_font.app import main
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        input("\nSomething went wrong (details above). Press Enter to close this window.")
        sys.exit(1)


if __name__ == "__main__":
    run()
