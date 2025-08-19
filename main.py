import torch
import gradio as gr
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

# Model card: stabilityai/stable-diffusion-xl-base-1.0
pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=dtype,
    use_safetensors=True,
)
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(device)

# Optional memory/speed toggles
pipe.enable_attention_slicing()
if device == "cuda":
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass  # xformers not available; continue

def greet(prompt):
    # prompt = "photo of a golden retriever wearing sunglasses at the beach, high detail"
    negative_prompt = "low quality, blurry, distorted"

    generator = torch.Generator(device=device).manual_seed(42)  # fixed seed for reproducibility
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=30,      # 20–40 is common
        guidance_scale=5.0,          # 4.5–7.5 is a useful range
        width=1024, height=1024,     # SDXL native size
        generator=generator,
    ).images[0]

    return image


demo = gr.Interface(
    fn=greet,
    inputs=["text"],
    outputs=[gr.Image()]
)

if __name__ == "__main__":
    demo.launch()