import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import time
import urllib.request
from pathlib import Path
from typing import Optional

from openai import OpenAI

PROMPT_FILE = Path("缺失图像网上实物参考与AI生成Prompt_最终版.md")
TEXT_FLOW_PROMPT_FILE = Path("纯文字流程框图重绘Prompt_精简版.md")
INPUT_IMAGE = Path("input.png")
MODEL = "gpt-image-2"
DEFAULT_SIZE = "1024x1024"
DEFAULT_TEXT_FLOW_SIZE = "1536x1024"
DEFAULT_TEXT_FLOW_FINAL_SIZE = "1920x1080"

client = OpenAI(
    api_key="sk-46da206a7479644475c3dc1a31e238efa644907ca60a77494b510e8377629d00",
    base_url="https://beeapi.ai/v1",
    timeout=300.0,
)

def slug_filename(value: str) -> str:
    value = re.sub(r"[\\/:*?\"<>|]+", "_", value.strip())
    value = re.sub(r"\s+", "", value)
    return value


def get_section(section_number: str) -> tuple[str, str]:
    markdown = PROMPT_FILE.read_text(encoding="utf-8")
    section_match = re.search(
        rf"## {re.escape(section_number)} ([^\n]+)\n(.*?)(?=\n---\n\n## \d{{2}} |\n## 建议优先生成顺序|\Z)",
        markdown,
        flags=re.S,
    )
    if not section_match:
        raise ValueError(f"没有在 Markdown 里找到“{section_number}”章节。")
    return section_match.group(1).strip(), section_match.group(2)


def extract_section_prompt(section_number: str) -> str:
    markdown = PROMPT_FILE.read_text(encoding="utf-8")

    unified_match = re.search(
        r"## 统一生成要求\s*```text\s*(.*?)\s*```",
        markdown,
        flags=re.S,
    )
    title, section_body = get_section(section_number)

    prompt_match = re.search(
        r"\*\*AI Prompt\*\*\s*```text\s*(.*?)\s*```",
        section_body,
        flags=re.S,
    )
    if not prompt_match:
        raise ValueError(f"没有在第 {section_number} 张图章节里找到 AI Prompt。")

    prompt_parts = []
    if unified_match:
        prompt_parts.append(unified_match.group(1).strip())
    prompt_parts.append(prompt_match.group(1).strip())
    prompt_parts.append(
        f"本次生成的是第 {section_number} 张图《{title}》。请基于上传的 input.png 原始机器人图进行图片编辑，保持同一个机器人原型：轮腿/五连杆结构、配送箱、传感器位置和工程样机质感应清晰可识别。"
    )
    return "\n\n".join(prompt_parts)


def get_text_flow_section(section_number: str) -> tuple[str, str]:
    markdown = TEXT_FLOW_PROMPT_FILE.read_text(encoding="utf-8")
    section_match = re.search(
        rf"## {re.escape(section_number)} ([^\n]+)\n\s*```text\s*(.*?)\s*```",
        markdown,
        flags=re.S,
    )
    if not section_match:
        raise ValueError(f"没有在纯文字流程框图 Markdown 里找到“{section_number}”章节。")
    return section_match.group(1).strip(), section_match.group(2).strip()


def list_text_flow_sections() -> list[str]:
    markdown = TEXT_FLOW_PROMPT_FILE.read_text(encoding="utf-8")
    return re.findall(r"^## (\d{2}) ", markdown, flags=re.M)


def extract_text_flow_prompt(section_number: str) -> str:
    markdown = TEXT_FLOW_PROMPT_FILE.read_text(encoding="utf-8")

    unified_match = re.search(
        r"## 统一风格 Prompt.*?```text\s*(.*?)\s*```",
        markdown,
        flags=re.S,
    )
    negative_match = re.search(
        r"负面提示：\s*```text\s*(.*?)\s*```",
        markdown,
        flags=re.S,
    )
    title, section_prompt = get_text_flow_section(section_number)

    prompt_parts = []
    if unified_match:
        prompt_parts.append(unified_match.group(1).strip())
    prompt_parts.append(
        "请严格按以下内容绘制本张流程图。图中文字必须使用下面给出的中文原文，保持清晰、准确、无乱码。"
    )
    prompt_parts.append(
        "统一要求：不要添加独立蓝色提示框、浅蓝提示条、底部总结条或装饰性信息栏；不要把提示信息画成横跨底部的蓝色框。"
    )
    prompt_parts.append(section_prompt)
    if negative_match:
        prompt_parts.append("负面提示：\n" + negative_match.group(1).strip())
    prompt_parts.append(f"本次生成的是第 {section_number} 张图《{title}》。")
    return "\n\n".join(prompt_parts)


def default_output_path(section_number: str) -> Path:
    title, _ = get_section(section_number)
    return Path(f"output_{section_number}_{slug_filename(title)}.png")


def default_text_flow_output_path(section_number: str) -> Path:
    title, _ = get_text_flow_section(section_number)
    return Path(f"output_textflow_{section_number}_{slug_filename(title)}.png")


def save_generated_image(image, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if getattr(image, "b64_json", None):
        output_path.write_bytes(base64.b64decode(image.b64_json))
    elif getattr(image, "url", None):
        with urllib.request.urlopen(image.url) as response:
            output_path.write_bytes(response.read())
    else:
        raise RuntimeError("接口没有返回 b64_json 或 url，无法保存图片。")

    print(f"已保存：{output_path}")
    return output_path


def generate_with_prompt(
    prompt: str,
    output_path: Path,
    size: str = DEFAULT_SIZE,
    input_image: Path = INPUT_IMAGE,
    quality: str = "high",
    input_fidelity: str = "high",
) -> Path:
    with input_image.open("rb") as image_file:
        resp = client.images.edit(
            model=MODEL,
            image=image_file,
            prompt=prompt,
            size=size,
            quality=quality,
            input_fidelity=input_fidelity,
        )

    image = resp.data[0]
    return save_generated_image(image, output_path)


def generate_image_with_prompt(
    prompt: str,
    output_path: Path,
    size: str = DEFAULT_TEXT_FLOW_SIZE,
    retries: int = 2,
) -> Path:
    for attempt in range(retries + 1):
        try:
            resp = client.images.generate(
                model=MODEL,
                prompt=prompt,
                size=size,
            )
            break
        except Exception:
            if attempt >= retries:
                raise
            wait_seconds = 5 * (attempt + 1)
            print(f"生成失败，{wait_seconds} 秒后重试：{output_path}")
            time.sleep(wait_seconds)

    image = resp.data[0]
    return save_generated_image(image, output_path)


def parse_size(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)x(\d+)", value)
    if not match:
        raise ValueError(f"尺寸格式应为 宽x高，例如 1920x1080，当前为：{value}")
    return int(match.group(1)), int(match.group(2))


def fit_image_to_canvas(
    source_path: Path,
    output_path: Path,
    canvas_size: tuple[int, int],
    margin: tuple[int, int] = (96, 72),
) -> Path:
    from PIL import Image

    image = Image.open(source_path).convert("RGB")
    max_size = (canvas_size[0] - margin[0], canvas_size[1] - margin[1])
    image.thumbnail(max_size, Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", canvas_size, "white")
    x = (canvas_size[0] - image.width) // 2
    y = (canvas_size[1] - image.height) // 2
    canvas.paste(image, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    print(f"已保存 16:9 版：{output_path}")
    return output_path


def generate_section(section_number: str, output_path: Optional[Path] = None) -> Path:
    output_path = output_path or default_output_path(section_number)
    prompt = extract_section_prompt(section_number)
    return generate_with_prompt(prompt, output_path)


def generate_text_flow_section(
    section_number: str,
    output_path: Optional[Path] = None,
    size: str = DEFAULT_TEXT_FLOW_SIZE,
    fit_16x9: bool = False,
    final_size: str = DEFAULT_TEXT_FLOW_FINAL_SIZE,
) -> Path:
    output_path = output_path or default_text_flow_output_path(section_number)
    prompt = extract_text_flow_prompt(section_number)
    generated_path = generate_image_with_prompt(prompt, output_path, size=size)
    if not fit_16x9:
        return generated_path

    final_path = generated_path.with_name(f"{generated_path.stem}_16x9{generated_path.suffix}")
    return fit_image_to_canvas(generated_path, final_path, parse_size(final_size))


def batch_text_flow_output_paths(section_number: str, output_dir: Path) -> tuple[Path, Path]:
    title, _ = get_text_flow_section(section_number)
    filename_base = f"output_textflow_{section_number}_{slug_filename(title)}"
    raw_path = output_dir / "raw" / f"{filename_base}.png"
    final_path = output_dir / f"{filename_base}_16x9.png"
    return raw_path, final_path


def generate_text_flow_batch(
    section_numbers: list[str],
    output_dir: Path,
    workers: int = 3,
    size: str = DEFAULT_TEXT_FLOW_SIZE,
    final_size: str = DEFAULT_TEXT_FLOW_FINAL_SIZE,
) -> list[Path]:
    canvas_size = parse_size(final_size)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "raw").mkdir(parents=True, exist_ok=True)

    def generate_one(section_number: str) -> Path:
        raw_path, final_path = batch_text_flow_output_paths(section_number, output_dir)
        prompt = extract_text_flow_prompt(section_number)
        print(f"开始生成第 {section_number} 张：{final_path.name}")
        generated_path = generate_image_with_prompt(prompt, raw_path, size=size)
        return fit_image_to_canvas(generated_path, final_path, canvas_size)

    completed: list[Path] = []
    failures: list[tuple[str, Exception]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_section = {
            executor.submit(generate_one, section_number): section_number
            for section_number in section_numbers
        }
        for future in as_completed(future_to_section):
            section_number = future_to_section[future]
            try:
                completed.append(future.result())
                print(f"完成第 {section_number} 张")
            except Exception as exc:
                failures.append((section_number, exc))
                print(f"第 {section_number} 张生成失败：{exc}")

    if failures:
        failed = "、".join(section for section, _ in failures)
        raise RuntimeError(f"以下章节生成失败：{failed}")
    return sorted(completed)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成指定章节图片")
    parser.add_argument("section", nargs="?", default="01", help="章节编号，例如 01、02、15")
    parser.add_argument("--output", type=Path, help="自定义输出图片路径")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output_textflow_all"),
        help="批量生成时的输出目录",
    )
    parser.add_argument(
        "--text-flow",
        action="store_true",
        help="读取纯文字流程框图重绘 Prompt 精简版并直接生成流程图",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="生成纯文字流程框图 Markdown 中的所有章节",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="批量生成并发数",
    )
    parser.add_argument(
        "--fit-16x9",
        action="store_true",
        help="单张生成后额外输出 16:9 白底版",
    )
    parser.add_argument(
        "--final-size",
        default=DEFAULT_TEXT_FLOW_FINAL_SIZE,
        help=f"16:9 成图尺寸，默认 {DEFAULT_TEXT_FLOW_FINAL_SIZE}",
    )
    parser.add_argument(
        "--size",
        default=None,
        help=f"生成尺寸，普通模式默认 {DEFAULT_SIZE}，纯文字流程图默认 {DEFAULT_TEXT_FLOW_SIZE}",
    )
    args = parser.parse_args()

    section_number = args.section.zfill(2)
    if args.text_flow:
        if args.all:
            generate_text_flow_batch(
                list_text_flow_sections(),
                output_dir=args.output_dir,
                workers=args.workers,
                size=args.size or DEFAULT_TEXT_FLOW_SIZE,
                final_size=args.final_size,
            )
            return

        generate_text_flow_section(
            section_number,
            args.output,
            size=args.size or DEFAULT_TEXT_FLOW_SIZE,
            fit_16x9=args.fit_16x9,
            final_size=args.final_size,
        )
    else:
        generate_section(section_number, args.output)


if __name__ == "__main__":
    main()
