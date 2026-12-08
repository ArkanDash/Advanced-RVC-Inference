"""
GUI Module for Advanced RVC Inference.

Launches the Gradio web interface for voice conversion,
training, and real-time processing.
"""

import argparse
import importlib
import sys
import logging
import signal
from pathlib import Path
from typing import Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def setup_environment():
    """Setup the environment for RVC operations."""
    # Add current directory to path
    cwd = Path.cwd()
    if str(cwd) not in sys.path:
        sys.path.insert(0, str(cwd))


def _setup_signal_handlers():
    """Setup signal handlers for graceful shutdown."""
    if sys.platform != 'win32':
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, shutting down gracefully...")
            sys.exit(0)
        signal.signal(signal.SIGTERM, signal_handler)
        signal.signal(signal.SIGINT, signal_handler)


def _load_css() -> str:
    """Collect the shell and terminal CSS used by the page."""
    from arvc.utils.variables import configs
    from arvc.app.tabs.terminal.terminal import TERMINAL_CSS

    css = ""
    shell = Path(__file__).resolve().parent.parent / "assets" / "ui" / "shell.css"
    if configs.get("use_shell_css", True) and shell.is_file():
        css = shell.read_text(encoding="utf-8")
    return css + "\n" + TERMINAL_CSS


def _style_kwargs(client_mode: bool) -> dict:
    """Theme, CSS and JS arguments (Blocks() before Gradio 6, launch() after)."""
    from arvc.utils.variables import theme
    from arvc.app.mainjs import js_code
    from arvc.assets.themes.loadThemes import load_theme

    kwargs = {"theme": load_theme(theme) or theme, "css": _load_css()}
    if client_mode:
        kwargs["js"] = js_code
    return kwargs


def _is_legacy_gradio() -> bool:
    import gradio as gr
    from packaging import version

    return version.parse(gr.__version__) < version.parse("6.0")


def _build_section(module: str, function: str, *args) -> None:
    """Build one top-level tab. A broken tab is logged and does not stop the app."""
    try:
        getattr(importlib.import_module(module), function)(*args)
    except Exception:  # noqa: BLE001
        logger.exception("Failed to build %s", function)


def create_app(client_mode: Optional[bool] = None):
    """Create the Gradio app: Convert, Realtime, Models, Training and Tools."""
    import gradio as gr

    from arvc.utils.variables import translations

    try:
        from arvc.utils.terminal import start_capture

        start_capture()
    except Exception as error:  # noqa: BLE001
        logger.warning("Terminal capture not started: %s", error)

    if client_mode is None:
        client_mode = "--client" in sys.argv

    kwargs = _style_kwargs(client_mode) if _is_legacy_gradio() else {}
    realtime = "realtime_client" if client_mode else "realtime"
    tabs = "arvc.app.tabs"

    with gr.Blocks(title="Advanced RVC Inference", **kwargs) as app:
        gr.Markdown("# Advanced RVC Inference")
        with gr.Tabs():
            _build_section(f"{tabs}.inference.inference", "inference_tab")
            _build_section(f"{tabs}.realtime.{realtime}", f"{realtime}_tab")
            _build_section(f"{tabs}.downloads.downloads", "download_tab")
            _build_section(f"{tabs}.training.training", "training_tab")
            _build_section(f"{tabs}.extra.extra", "extra_tab", app)

        with gr.Accordion("Terms of use", open=False):
            gr.Markdown(translations["terms_of_use"])
            gr.Markdown(translations["exemption"])

    return app


def launch(
    share: bool = False,
    server_name: Optional[str] = None,
    server_port: Optional[int] = None,
    inbrowser: bool = False,
    show_error: bool = False,
) -> int:
    """
    Launch the web interface.

    An explicit host or port wins over the values in config.json.
    Returns 0 on success and 1 on failure.
    """
    setup_environment()
    _setup_signal_handlers()

    try:
        from arvc.utils.variables import config, configs, allow_disk

        client_mode = "--client" in sys.argv
        app = create_app(client_mode)

        host = server_name or configs.get("server_name", "0.0.0.0")
        port = server_port or configs.get("app_port", 7860)
        assets = str(Path(__file__).resolve().parent.parent / "assets")

        options = dict(
            server_name=host,
            server_port=port,
            show_error=show_error,
            inbrowser=inbrowser or "--open" in sys.argv,
            share=share or "--share" in sys.argv,
            allowed_paths=list(allow_disk or []) + [assets],
        )
        if not _is_legacy_gradio():
            options.update(_style_kwargs(client_mode))

        logger.info("Device: %s", config.device.replace("privateuseone", "dml"))
        try:
            app.launch(**options)
        except Exception as error:
            message = str(error).lower()
            if not options["share"] or not ("tunnel" in message or "share" in message):
                raise
            logger.warning("Share link failed, retrying with local access only")
            app.launch(**{**options, "share": False})
        return 0
    except Exception:  # noqa: BLE001
        logger.exception("Failed to launch the web interface")
        return 1


def main() -> int:
    """Command line entry point (``rvc-gui``)."""
    parser = argparse.ArgumentParser(description="Launch Advanced RVC Inference GUI")
    parser.add_argument("--host", help="Host to bind to")
    parser.add_argument("--port", type=int, help="Port to bind to")
    parser.add_argument("--share", action="store_true", help="Create a public URL")
    parser.add_argument("--no-share", action="store_true", help="Local access only")
    parser.add_argument("--open", action="store_true", help="Open in browser")
    args, _unknown = parser.parse_known_args()

    if args.no_share and "--share" in sys.argv:
        sys.argv.remove("--share")

    return launch(
        share=args.share and not args.no_share,
        server_name=args.host,
        server_port=args.port,
        inbrowser=args.open,
    )


if __name__ == "__main__":
    sys.exit(main())
