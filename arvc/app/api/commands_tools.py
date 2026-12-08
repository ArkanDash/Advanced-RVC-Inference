"""
Extra ``rvc-cli`` commands that mirror the tools available in the web UI.

Engine modules are imported inside each command so ``--help`` stays fast.
Every command returns 0 on success and 1 on failure.
"""

import os
import time

AUDIO_FORMATS = ["wav", "mp3", "flac", "ogg"]
WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]


def _done(result) -> int:
    if result:
        print(result)
        return 0
    return 1


def cmd_tts(args):
    from arvc.engine.rvc.infer.tts import TTS

    return _done(TTS(args.text, args.voice, args.speed, args.output, args.pitch, args.google, args.srt))


def cmd_srt(args):
    from arvc.engine.rvc.infer.csrt import create_srt

    output = args.output or os.path.splitext(args.input)[0] + ".srt"
    result = create_srt(args.model_size, args.input, output, args.word_timestamps)
    return _done(result[0] and result[0]["value"])


def cmd_f0_extract(args):
    from arvc.engine.rvc.infer.f0_extract import f0_extract

    text_path, image_path = f0_extract(args.input, args.method, args.onnx)
    return _done(text_path and f"{text_path}\n{image_path}")


def cmd_model_info(args):
    from arvc.utils.model_utils import model_info

    return _done(model_info(args.model))


def cmd_fusion(args):
    from arvc.utils.model_utils import fusion_model

    message, path = fusion_model(args.name, args.model_a, args.model_b, args.ratio)
    if not path:
        print(message or "Model fusion failed")
        return 1
    return _done(path)


def cmd_export_onnx(args):
    from arvc.utils.model_utils import onnx_export

    return _done(onnx_export(args.model))


def cmd_download_audio(args):
    from arvc.downloader.downloads import download_url

    return _done(download_url(args.url)[0])


def cmd_download_pretrained(args):
    from arvc.downloader.downloads import download_pretrained_model
    from arvc.utils.variables import translations

    source = translations.get("download_url", "Download from URL")
    result = download_pretrained_model(source, args.d_url, args.g_url)
    return 0 if result == translations["success"] else 1


def cmd_hf_upload(args):
    from arvc.uploader.huggingface import hf_upload_training, list_model_files

    files = args.files or list_model_files(args.model_name)
    token = os.environ.get("HF_TOKEN")
    return _done(hf_upload_training(args.model_name, files, token, args.repo, args.private))


def cmd_hf_download(args):
    from arvc.uploader.huggingface import hf_load_training

    result = hf_load_training(args.repo, os.environ.get("HF_TOKEN"), args.name)
    return _done(result if result and result.startswith("Loaded") else None)


def cmd_tensorboard(args):
    from arvc.app.run_tensorboard import launch_tensorboard

    print(launch_tensorboard())
    try:
        while True:
            time.sleep(5)
    except KeyboardInterrupt:
        return 0


def cmd_whisper_convert(args):
    from arvc.engine.rvc.infer.inference import convert_with_whisper

    second = args.model_2 or args.model
    output = args.output or os.path.splitext(args.input)[0] + f"_converted.{args.format}"
    result = convert_with_whisper(
        num_spk=args.speakers, model_size=args.model_size, cleaner=False, clean_strength=0.7,
        autotune=False, f0_autotune_strength=1.0, checkpointing=False,
        model_1=args.model, model_2=second,
        model_index_1=args.index or "", model_index_2=args.index_2 or "",
        pitch_1=args.pitch, pitch_2=args.pitch_2, index_strength_1=0.5, index_strength_2=0.5,
        export_format=args.format, input_audio=args.input, output_audio=output,
        predictor_onnx=False, method=args.f0_method, hybrid_method="", hop_length=160,
        embed_mode="fairseq", embedders="hubert_base", custom_embedders="",
        resample_sr=0, filter_radius=3, rms_mix_rate=1.0, protect=0.33,
        formant_shifting=False, formant_qfrency_1=1.0, formant_timbre_1=1.0,
        formant_qfrency_2=1.0, formant_timbre_2=1.0,
        proposal_pitch=False, proposal_pitch_threshold=255.0,
    )
    return _done(result)


def register(subparsers):
    """Add the tool commands to the main ``rvc-cli`` parser."""

    def add(name, func, help_text):
        parser = subparsers.add_parser(name, help=help_text, description=help_text)
        parser.set_defaults(func=func)
        return parser

    p = add("tts", cmd_tts, "Text to speech")
    p.add_argument("-t", "--text", default="", help="Text to speak")
    p.add_argument("--srt", default="", help="Read from an .srt file instead of --text")
    p.add_argument("-v", "--voice", default="en-US-AriaNeural", help="Voice name")
    p.add_argument("-o", "--output", default="tts.wav", help="Output file")
    p.add_argument("--speed", type=int, default=0, help="Speed change")
    p.add_argument("--pitch", type=int, default=0, help="Pitch change")
    p.add_argument("--google", action="store_true", help="Use Google TTS")

    p = add("srt", cmd_srt, "Create subtitles from audio with Whisper")
    p.add_argument("-i", "--input", required=True)
    p.add_argument("-o", "--output")
    p.add_argument("--model_size", default="medium", choices=WHISPER_MODELS)
    p.add_argument("--word_timestamps", action="store_true")

    p = add("f0-extract", cmd_f0_extract, "Extract a pitch (F0) curve")
    p.add_argument("-i", "--input", required=True)
    p.add_argument("--method", default="rmvpe")
    p.add_argument("--onnx", action="store_true")

    p = add("model-info", cmd_model_info, "Show model metadata")
    p.add_argument("model", help="Path to a .pth or .onnx model")

    p = add("fusion", cmd_fusion, "Merge two .pth models")
    p.add_argument("model_a")
    p.add_argument("model_b")
    p.add_argument("-n", "--name", required=True, help="Name of the merged model")
    p.add_argument("--ratio", type=float, default=0.5)

    p = add("export-onnx", cmd_export_onnx, "Convert a .pth model to ONNX")
    p.add_argument("model")

    p = add("download-audio", cmd_download_audio, "Download audio from a video URL")
    p.add_argument("url")

    p = add("download-pretrained", cmd_download_pretrained, "Download pretrained D and G weights")
    p.add_argument("--d_url", required=True)
    p.add_argument("--g_url", required=True)

    p = add("hf-upload", cmd_hf_upload, "Upload training files (token from HF_TOKEN)")
    p.add_argument("model_name")
    p.add_argument("--repo", help="Target repository id")
    p.add_argument("--files", nargs="+", help="Files to upload (default: essential files)")
    p.add_argument("--private", action="store_true")

    p = add("hf-download", cmd_hf_download, "Download training files (token from HF_TOKEN)")
    p.add_argument("repo")
    p.add_argument("--name", help="Local model name")

    add("tensorboard", cmd_tensorboard, "Start TensorBoard")

    p = add("whisper-convert", cmd_whisper_convert, "Convert a multi-speaker recording")
    p.add_argument("-i", "--input", required=True)
    p.add_argument("-m", "--model", required=True, help="Model for speaker 1")
    p.add_argument("--model_2", help="Model for speaker 2 (default: same as --model)")
    p.add_argument("--index")
    p.add_argument("--index_2")
    p.add_argument("-o", "--output")
    p.add_argument("-f", "--format", default="wav", choices=AUDIO_FORMATS)
    p.add_argument("--speakers", type=int, default=2)
    p.add_argument("--model_size", default="medium", choices=WHISPER_MODELS)
    p.add_argument("--pitch", type=int, default=0)
    p.add_argument("--pitch_2", type=int, default=0)
    p.add_argument("--f0_method", default="rmvpe")
