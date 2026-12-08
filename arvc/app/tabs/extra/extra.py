import gradio as gr


from arvc.utils.variables import translations, configs
from arvc.app.tabs.plugins.plugins import plugins_tab
from arvc.app.tabs.report.report import report_tab
from arvc.app.tabs.terminal.terminal import terminal_tab
from arvc.app.tabs.extra.child.fusion import fusion_tab
from arvc.app.tabs.extra.child.read_model import read_model_tab
from arvc.app.tabs.extra.child.f0_extract import f0_extract_tab
from arvc.app.tabs.extra.child.create_srt import create_srt_tab
from arvc.app.tabs.extra.child.convert_model import convert_model_tab
from arvc.app.tabs.extra.child.settings import settings_tab
from arvc.app.tabs.extra.child.rmvpe_high_register import rmvpe_high_register_tab

def extra_tab(app):
    with gr.TabItem(translations["extra"], visible=configs.get("extra_tab", True)):
        with gr.TabItem(translations["settings"], visible=configs.get("settings_tab", True)):
            gr.Markdown(translations["settings_markdown"])
            settings_tab(app)
            # RMVPE high-register correction (ported from Applio)
            try:
                rmvpe_high_register_tab()
            except Exception as exc:
                import logging
                logging.getLogger(__name__).warning(
                    "rmvpe_high_register tab failed: %s", exc
                )

        with gr.TabItem(translations["fusion"], visible=configs.get("fusion_tab", True)):
            gr.Markdown(translations["fusion_markdown"])
            fusion_tab()

        with gr.TabItem(translations["read_model"], visible=configs.get("read_tab", True)):
            gr.Markdown(translations["read_model_markdown"])
            read_model_tab()

        with gr.TabItem(translations["convert_model"], visible=configs.get("onnx_tab", True)):
            gr.Markdown(translations["pytorch2onnx"])
            convert_model_tab()

        with gr.TabItem(translations["f0_extractor_tab"], visible=configs.get("f0_extractor_tab", True)):
            gr.Markdown(translations["f0_extractor_markdown"])
            f0_extract_tab()

        with gr.TabItem(translations["create_srt_tab"], visible=configs.get("create_srt_tab", True)):
            gr.Markdown(translations["create_srt_markdown"])
            create_srt_tab()

        plugins_tab(app)

        with gr.TabItem(translations.get("report", "Report")):
            report_tab()

        with gr.TabItem(translations.get("terminal", "Terminal")):
            terminal_tab()
