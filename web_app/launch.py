"""
Quick launch script for IRIS Web Application.
Run this script from the project root directory.

This helper will:
- Use GRADIO_SERVER_PORT env var if set.
- Otherwise let Gradio auto-select a free port (avoids "port already in use" errors).
"""

import os
import sys
from pathlib import Path

# Add web_app to path
web_app_dir = Path(__file__).parent
sys.path.insert(0, str(web_app_dir))


def _get_server_port() -> int | None:
    """Return an explicit port from env, or None to let Gradio choose."""
    port_str = os.getenv("GRADIO_SERVER_PORT")
    if not port_str:
        return None
    try:
        return int(port_str)
    except ValueError:
        return None


if __name__ == "__main__":
    print("\n" + "=" * 80)
    # Avoid non-ASCII emoji here to prevent Windows console encoding issues.
    print("IRIS Medical Image Segmentation Web Application")
    print("=" * 80)

    port = _get_server_port()
    if port is None:
        print("\nStarting Gradio interface on an available port (auto-selected)...")
    else:
        print(f"\nStarting Gradio interface on port {port} (GRADIO_SERVER_PORT)...")
    print("Once started, open your browser to the printed URL.")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 80 + "\n")

    # Import and run the app
    from app import demo

    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=port,
        show_error=True,
        quiet=False,
    )
