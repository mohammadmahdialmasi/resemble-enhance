import gradio as gr
import torch
import torchaudio

from resemble_enhance.enhancer.inference import denoise, enhance

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


def _fn(path, solver, nfe, tau, denoising):
    if path is None:
        return None, None

    solver = solver.lower()
    nfe = int(nfe)

    dwav, sr = torchaudio.load(path)
    dwav = dwav.mean(dim=0)
    if dwav.numel() == 0:
        raise ValueError("The uploaded audio file is empty.")

    wav1, denoised_sr = denoise(dwav, sr, device)
    enhance_input = wav1 if denoising else dwav
    enhance_sr = denoised_sr if denoising else sr
    wav2, enhanced_sr = enhance(
        enhance_input,
        enhance_sr,
        device,
        nfe=nfe,
        solver=solver,
        lambd=0.0,
        tau=tau,
    )

    wav1 = wav1.cpu().numpy()
    wav2 = wav2.cpu().numpy()

    return (denoised_sr, wav1), (enhanced_sr, wav2)


def main():
    inputs: list = [
        gr.Audio(
            type="filepath",
            format="wav",
            sources=["upload"],
            label="صدای ورودی / Input audio (WAV)",
        ),
        gr.Dropdown(
            choices=["Midpoint", "RK4", "Euler"],
            value="Midpoint",
            label="حل‌گر مدل / CFM ODE solver",
        ),
        gr.Slider(
            minimum=1,
            maximum=128,
            value=64,
            step=1,
            label="تعداد ارزیابی مدل / CFM function evaluations",
        ),
        gr.Slider(
            minimum=0,
            maximum=1,
            value=0.5,
            step=0.01,
            label="دمای پیشین / CFM prior temperature",
        ),
        gr.Checkbox(
            value=False,
            label="ورودی حذف‌نویز‌شده برای بهبود / Enhance the denoised audio",
        ),
    ]

    outputs: list = [
        gr.Audio(label="صدای حذف‌نویز‌شده / Denoised audio"),
        gr.Audio(label="صدای بهبودیافته / Enhanced audio"),
    ]

    interface = gr.Interface(
        fn=_fn,
        title="بهبود گفتار / Resemble Enhance",
        description=(
            "فایل WAV را بارگذاری کنید. مدل برای پردازش به تشخیص زبان یا تبدیل گفتار به متن نیاز ندارد. "
            "Upload a WAV file. Enhancement does not require language detection or speech transcription."
        ),
        inputs=inputs,
        outputs=outputs,
    )

    interface.launch()


if __name__ == "__main__":
    main()
