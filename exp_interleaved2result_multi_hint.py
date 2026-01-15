import base64
import json
import os
import re
import sys
import requests
import logging
import threading
import shutil
import time
from openai import (
    OpenAI,
    APIError,
    APIConnectionError,
    RateLimitError,
    AuthenticationError,
)
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# --- 全局日志配置 (仅用于主线程的启动/结束信息) ---
main_logger = logging.getLogger("main_logger")
main_logger.setLevel(logging.INFO)
if not main_logger.handlers:
    main_console_handler = logging.StreamHandler()
    main_console_handler.setLevel(logging.INFO)
    main_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    main_console_handler.setFormatter(main_formatter)
    main_logger.addHandler(main_console_handler)

log_lock = threading.Lock()

DEFAULT_TIMEOUT = 200.0

# --- 新增: 从外部文件加载模型配置的函数 ---
def load_model_configs(config_path):
    """从指定的JSON文件路径加载模型配置。"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            configs = json.load(f)
        main_logger.info(f"成功从 '{config_path}' 加载模型配置。")
        return configs
    except FileNotFoundError:
        main_logger.error(f"错误: 配置文件 '{config_path}' 未找到。请确保该文件存在于正确的目录中。")
        return None
    except json.JSONDecodeError:
        main_logger.error(f"错误: 配置文件 '{config_path}' 格式无效。请检查JSON语法。")
        return None
    except Exception as e:
        main_logger.error(f"加载配置文件时发生未知错误: {e}")
        return None

# --- 新增: 加载提示数据的函数 ---
def load_hint_data(hint_path):
    """从指定的JSON文件路径加载解题策略提示。"""
    try:
        with open(hint_path, 'r', encoding='utf-8') as f:
            hints = json.load(f)
        main_logger.info(f"成功从 '{hint_path}' 加载提示数据。")
        return hints
    except FileNotFoundError:
        main_logger.warning(f"警告: 提示文件 '{hint_path}' 未找到。将不使用解题策略提示。")
        return {}
    except json.JSONDecodeError:
        main_logger.error(f"错误: 提示文件 '{hint_path}' 格式无效。将不使用解题策略提示。")
        return {}
    except Exception as e:
        main_logger.error(f"加载提示文件时发生未知错误: {e}")
        return {}

# --- 修改: 加载配置文件的逻辑 ---
# 定义配置文件路径
CONFIG_FILE_PATH = "model_configs.json"
HINT_FILE_PATH = "solution_method_translated.json"
# 在脚本启动时加载配置
MODEL_CONFIGS = load_model_configs(CONFIG_FILE_PATH)
HINT_DATA = load_hint_data(HINT_FILE_PATH)
# 如果模型配置加载失败，则无法继续运行，直接退出
if MODEL_CONFIGS is None:
    main_logger.info("因模型配置加载失败，程序即将退出。")
    sys.exit(1)


def encode_image(image_path):
    """将图片文件编码为 Base64 字符串，并附带 MIME 类型前缀"""
    with open(image_path, "rb") as f:
        img_bytes = f.read()
        img_base64 = base64.b64encode(img_bytes).decode("utf-8")
    if image_path.lower().endswith(".png"):
        mime_type = "image/png"
    elif image_path.lower().endswith(".gif"):
        mime_type = "image/gif"
    else:
        mime_type = "image/jpeg"
    return f"data:{mime_type};base64,{img_base64}"

def encode_video(video_path):
    """【新增】将视频文件编码为 Base64 字符串，并附带 MIME 类型前缀"""
    with open(video_path, "rb") as video_file:
        video_base64 = base64.b64encode(video_file.read()).decode('utf-8')
    if video_path.lower().endswith(".mov"):
        mime_type = "video/mov"
    elif video_path.lower().endswith(".avi"):
        mime_type = "video/avi"
    else: # 默认为 mp4
        mime_type = "video/mp4"
    return f"data:{mime_type};base64,{video_base64}"


# --- API 调用函数 ---
def _call_openai_api(model_name, config, content_payload):
    timeout_time = config.get("timeout", DEFAULT_TIMEOUT)
    client = OpenAI(
        base_url=config.get("base_url").replace("/chat/completions", ""),
        api_key=config.get("api_key"),
        default_headers={"User-Agent": "Mozilla/5.0"},
        timeout=timeout_time,
    )
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": content_payload}],
        stream=False,
        max_tokens=8192,
    )
    if response and response.choices:
        choice = response.choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason is None or finish_reason == "length":
            return "GPT_API_ERROR: An issue of length truncation has occurred.(API)"
        return response.choices[0].message.content
    raise ValueError(f"API Response Invalid: {response}")


def _call_requests_api(model_name, config, content_payload):
    timeout_time = config.get("timeout", DEFAULT_TIMEOUT)
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    data = {
        "model": model_name,
        "messages": [{"role": "user", "content": content_payload}],
        "stream": False,
    }
    response = requests.post(
        config.get("base_url"), headers=headers, data=json.dumps(data), timeout=timeout_time
    )
    response.raise_for_status()
    response_json = response.json()
    if response_json.get("choices"):
        choice = response_json.get("choices")[0]
        finish_reason = choice.get("finish_reason", None)
        print(f"finish_reason: {finish_reason}")
        if finish_reason is None or finish_reason == "length":
            return "GPT_API_ERROR: An issue of length truncation has occurred.(API)"
        return response_json["choices"][0].get("message", {}).get("content")
    raise ValueError(f"Request Response Invalid: {response.text}")


def _call_azure_api(model_name, config, content_payload):
    # print(content_payload)
    timeout_time = config.get("timeout", DEFAULT_TIMEOUT)
    headers = {"Content-Type": "application/json", "api-key": config.get("api_key")}
    data = {"messages": [{"role": "user", "content": content_payload}], "max_tokens": 8192 }
    response = requests.post(
        config.get("base_url"), headers=headers, data=json.dumps(data), timeout=timeout_time
    )
    response.raise_for_status()
    response_json = response.json()
    if response_json.get("choices"):
        choice = response_json["choices"][0]

        finish_reason = choice.get("finish_reason", None)
        print()
        if finish_reason is None or finish_reason == "length":
            return "GPT_API_ERROR: An issue of length truncation has occurred.(API)"
        return response_json["choices"][0].get("message", {}).get("content")
    raise ValueError(f"Request Response Invalid: {response.text}")


# --- 主调用函数 (已修改，增加重试逻辑并修正图文混排) ---
def gpt_und(content, model_name="gpt-4o"):
    config = MODEL_CONFIGS.get(model_name)
    if not config:
        return f"GPT_API_ERROR: Config not found for model '{model_name}'."

    try:
        if isinstance(content, str):
            content_list_intermediate = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            content_list_intermediate = content
        else:
            raise TypeError("Input 'content' must be a str or list.")

        processed_list = []
        for item in content_list_intermediate:
            item_type = item.get("type")
            if item_type == "text":
                processed_list.append({"type": "text", "text": item.get("text", "")})
            elif item_type == "image":
                if not config.get("supports_multimodal", False):
                    main_logger.warning(f"Model '{model_name}' does not support images. Ignoring image.")
                    continue
                img_path = item.get("path")
                if not img_path or not os.path.exists(img_path): raise ValueError(f"Image path does not exist: {img_path}")
                processed_list.append({"type": "image_url", "image_url": {"url": encode_image(img_path)}})
            elif item_type == "video":
                if not config.get("supports_video", False):
                    main_logger.warning(f"Model '{model_name}' does not support video. Ignoring video.")
                    continue
                video_path = item.get("path")
                if not video_path or not os.path.exists(video_path): raise ValueError(f"Video path does not exist: {video_path}")
                processed_list.append({"type": "image_url", "image_url": {"url": encode_video(video_path)}})

        merged_list = []
        for item in processed_list:
            if item["type"] == "text" and merged_list and merged_list[-1]["type"] == "text":
                merged_list[-1]["text"] += item["text"]
            else:
                merged_list.append(item)

        if not merged_list: raise ValueError("The final content payload is empty.")
        content_payload = merged_list[0]["text"] if len(merged_list) == 1 and merged_list[0]["type"] == "text" else merged_list

    except Exception as e:
        return f"GPT_API_ERROR: Pre-processing failed: {e}"

    last_exception = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            call_method = config.get("call_method", "openai")
            if call_method == "requests":
                return _call_requests_api(model_name, config, content_payload)
            elif call_method == "azure":
                return _call_azure_api(model_name, config, content_payload)
            else:
                return _call_openai_api(model_name, config, content_payload)

        except AuthenticationError as e:
            main_logger.error(f"Authentication error for model '{model_name}'. Will not retry. Error: {e}")
            return f"GPT_API_ERROR: Authentication Failed: {e}"
        except (APIConnectionError, RateLimitError, APIError, requests.exceptions.RequestException, ValueError) as e:
            last_exception = e
            if attempt < MAX_RETRIES:
                delay = RETRY_DELAY_BASE_SECONDS * (2 ** attempt)
                main_logger.warning(f"Model '{model_name}' call failed on attempt {attempt + 1}/{MAX_RETRIES + 1}. Retrying in {delay:.1f}s...")
                time.sleep(delay)
            else:
                main_logger.error(f"Model '{model_name}' call failed after {MAX_RETRIES + 1} attempts.")
        except Exception as e:
            main_logger.error(f"An unexpected non-retryable error occurred for model '{model_name}': {e}")
            return f"GPT_API_ERROR: Unexpected error: {e}"

    return f"GPT_API_ERROR: After {MAX_RETRIES + 1} attempts, the final error was: {last_exception}"

# --- 自动化测试核心函数 ---
def parse_text_with_images(text, image_base_path="."):
    content_list = []
    parts = re.split(r'(<[^>]+?\.(?:png|jpg|jpeg)>)', text)
    for part in parts:
        if re.match(r'<[^>]+?\.(?:png|jpg|jpeg)>', part):
            image_filename = part.strip('<>')
            image_path = os.path.join(image_base_path, image_filename)
            content_list.append({"type": "image", "path": image_path})
        elif part:
            content_list.append({"type": "text", "text": part})
    return content_list

def extract_answer(response_text):
    if not isinstance(response_text, str) or "GPT_API_ERROR" in response_text:
        return None
    if "</think>" in response_text:
        response_text = response_text.split("</think>", 1)[-1]
    match = re.search(r'[\s\W\({\[]*([A-D])[\s\W\)\}\]]*$', response_text.strip())
    if match:
        return match.group(1)
    found = re.findall(r'[A-D]', response_text)
    if found:
        return found[-1]
    return None

def construct_prompt(task_item, num_examples, include_analysis, include_video, include_hint, image_base_path, video_base_path):
    content = []
    initial_prompt = "You are a problem-solving expert. Your mission is to analyze and solve the following multiple-choice question.\n"
    content.extend(parse_text_with_images(initial_prompt, image_base_path))

    if num_examples > 0:
        # examples_intro = f"\nFirst, I will provide you with {num_examples} example(s) of the same type for you to learn from. Please study their problem-solving process.\n"
        example_intro = f"\nTo guide you, here are {num_examples} example(s) demonstrating the required problem-solving process and output format.\n"
        content.extend(parse_text_with_images(example_intro, image_base_path))
        for i in range(1, num_examples + 1):
            example_item = task_item.get(f"example_{i}")
            if not example_item: continue

            # example_header = f"\n--- Example {i} Start ---\n"
            # content.extend(parse_text_with_images(example_header, image_base_path))


            # problem_text = f"Problem: {example_item.get('question', {}).get('question_text_en', '')}\n"
            # content.extend(parse_text_with_images(problem_text, image_base_path))
            content.extend(parse_text_with_images(f"\n## Example {i}\n", image_base_path))
            content.extend(parse_text_with_images(f"**Problem:** {example_item.get('question', {}).get('question_text_en', '')}\n", image_base_path))

            example_options_text = "**Options:**\n"
            for opt_key, opt_val in example_item.get("options", {}).items():
                example_options_text += f"{opt_key.strip()}: {opt_val.get('answer_text_en', '').strip()}\n"
            content.extend(parse_text_with_images(example_options_text, image_base_path))

            # answer_text = f"Correct Answer: {example_item.get('answer', '')}\n"
            # content.extend(parse_text_with_images(answer_text, image_base_path))
            content.extend(parse_text_with_images(f"**Correct Answer:** {example_item.get('answer', '')}\n", image_base_path))

            if include_analysis:
                # analysis_text = f"Analysis for Example {i}: {example_item.get('analysis', {}).get('analysis_text_en', '')}\n"
                # content.extend(parse_text_with_images(analysis_text, image_base_path))
                content.extend(parse_text_with_images(f"**Analysis:** {example_item.get('analysis', {}).get('analysis_text_en', '')}\n", image_base_path))

            if include_video:
                video_filename = example_item.get("video")
                if video_filename:
                    video_path = os.path.join(video_base_path, video_filename)
                    # video_text = f"Video Explanation for Example {i}: This example is associated with the video explanation '{video_filename}'. Please learn from it.\n"
                    video_text = "A supplementary video is provided with this example, visually explaining the solution and analysis.\n"
                    content.extend(parse_text_with_images(video_text, image_base_path))
                    content.append({"type": "video", "path": video_path})

            # example_footer = f"\n--- Example {i} End ---\n"
            # content.extend(parse_text_with_images(example_footer, image_base_path))
            content.extend(parse_text_with_images(f"## End of Example {i}\n", image_base_path))

    target_exam = task_item.get("target", {})

    # 【核心修改】: 在目标问题前插入提示
    if include_hint:
        exam_point = task_item.get("exam_point")
        if exam_point and HINT_DATA and exam_point in HINT_DATA:
            hint_text = HINT_DATA[exam_point].get("solution_method_en", "")
            if hint_text:
                # hint_prompt = f"\nHere is a general strategy for this type of problem that you can refer to if you find it useful: {hint_text}\n"
                hint_prompt = f"\n**Helpful Hint**: Before you begin, consider this guiding strategy for this type of problem: {hint_text}\n"
                content.extend(parse_text_with_images(hint_prompt, image_base_path))

    if num_examples > 0 or include_hint:
        # target_intro = "\nNow, based on the materials you have studied, please solve the following problem.\n"
        target_intro = "\nNow, it's your turn. Apply the same reasoning process demonstrated in the examples to solve the problem below.\n"
    else:
        # target_intro = "\nPlease solve the following problem directly.\n"
        target_intro = "\nNow, please analyze and solve the following problem.\n"
    content.extend(parse_text_with_images(target_intro, image_base_path))

    # target_header = "\n--- Target Problem ---\n"
    # content.extend(parse_text_with_images(target_header, image_base_path))
    # target_problem_text = f"Problem: {target_exam.get('question', {}).get('question_text_en', '')}\n"
    # content.extend(parse_text_with_images(target_problem_text, image_base_path))
    content.extend(parse_text_with_images("\n--- Your Task ---\n", image_base_path))
    content.extend(parse_text_with_images(f"**Problem:** {target_exam.get('question', {}).get('question_text_en', '')}\n", image_base_path))

    target_options_text = "**Options:**\n"
    for opt_key, opt_val in target_exam.get("options", {}).items():
        target_options_text += f"{opt_key.strip()}: {opt_val.get('answer_text_en', '').strip()}\n"
    content.extend(parse_text_with_images(target_options_text, image_base_path))
    # final_instruction = "\nCarefully solve the multiple-choice question, reasoning step by step. Provide only the letter of the correct choice as your final answer. The last line of your response must be formatted exactly as: Answer: $LETTER (without quotes), where LETTER corresponds to the correct option. "
    final_instruction = "\nFirst, provide your detailed step-by-step analysis. After your analysis is complete, you **MUST** conclude your entire response with the final answer. This final line **MUST** be on a new line and follow the **EXACT** format below: Answer: [LETTER], where [LETTER] corresponds to the correct option."
    content.extend(parse_text_with_images(final_instruction, image_base_path))
    return content

def run_single_experiment(task_item, model_name, num_examples, with_analysis, with_video, with_hint, image_base_path, video_base_path, logger):
    task_id = task_item.get('id', 'N/A')
    ground_truth_answer = task_item.get("target", {}).get("answer", "").strip()

    # 【核心修改】: 更新字段命名逻辑以包含 hint
    if num_examples == 0:
        # response_field = f"{model_name}_0_example_response"
        # answer_field = f"{model_name}_0_example_answer"
        # is_correct_field = f"{model_name}_0_example_is_correct"
        # experiment_desc = "0 examples"

        # 0-shot 实验的字段名现在也包含 hint
        analysis_str = "with" if with_analysis else "no"
        video_str = "with" if with_video else "no"
        hint_str = "with" if with_hint else "no"
        response_field = f"{model_name}_{hint_str}_hint_0_example_response"
        answer_field = f"{model_name}_{hint_str}_hint_0_example_answer"
        is_correct_field = f"{model_name}_{hint_str}_hint_0_example_is_correct"
        experiment_desc = f"{hint_str}_hint, 0 examples"
    else:
        analysis_str = "with" if with_analysis else "no"
        video_str = "with" if with_video else "no"
        hint_str = "with" if with_hint else "no"
        response_field = f"{model_name}_{analysis_str}_analysis_{video_str}_video_{hint_str}_hint_{num_examples}_example_response"
        answer_field = f"{model_name}_{analysis_str}_analysis_{video_str}_video_{hint_str}_hint_{num_examples}_example_answer"
        is_correct_field = f"{model_name}_{analysis_str}_analysis_{video_str}_video_{hint_str}_hint_{num_examples}_example_is_correct"
        experiment_desc = f"{analysis_str}_analysis, {video_str}_video, {hint_str}_hint, {num_examples} example(s)"

    existing_response = task_item.get(response_field)
    if existing_response and "GPT_API_ERROR" not in str(existing_response):
        logger.info(f"Task ID: {task_id} | Model: {model_name} | Experiment: {experiment_desc} | Status: SKIPPED (Valid result exists)")
        return None

    run_status_detail = "(First attempt)"
    if response_field in task_item:
        run_status_detail = "(Retrying failed attempt)"

    interleaved_content = construct_prompt(task_item, num_examples, with_analysis, with_video, with_hint, image_base_path, video_base_path)
    response = gpt_und(interleaved_content, model_name=model_name)
    extracted_answer = extract_answer(response)

    is_correct = 0
    if ground_truth_answer and extracted_answer:
        if extracted_answer.strip() == ground_truth_answer:
            is_correct = 1

    result = {
        response_field: response,
        answer_field: extracted_answer,
        is_correct_field: is_correct
    }

    prompt_for_log = json.dumps(interleaved_content, indent=2, ensure_ascii=False)
    log_message = (
        f"Task ID: {task_id} | Model: {model_name} | Experiment: {experiment_desc} | Status: COMPLETED {run_status_detail}\n"
        f"  - CONSTRUCTED PROMPT:\n{prompt_for_log}\n"
        f"  - Ground Truth Answer: {ground_truth_answer}\n"
        f"  - Field '{response_field}': {' '.join(str(response).split())}\n"
        f"  - Field '{answer_field}': {extracted_answer}\n"
        f"  - Field '{is_correct_field}': {is_correct}"
    )
    logger.info(log_message)

    return result

def run_all_experiments_for_task(task_item, models_to_test, image_base_path, video_base_path, logger, max_experiment_workers, max_examples):
    task_id = task_item.get('id', 'N/A')
    all_experiments = []

    for model_name in models_to_test:
        config = MODEL_CONFIGS.get(model_name)
        if not config: continue

        for num_examples in range(0, max_examples + 1):
            if num_examples == 0:
                # 0-shot 实验只有一种情况，不包含 analysis, video, hint
                # all_experiments.append((model_name, 0, False, False, False))
                for hint_option in HINT_MATERIALS:
                    with_hint = (hint_option == "with_hint")
                    all_experiments.append((model_name, 0, False, False, with_hint))

            else:
                # 【核心修改】: 根据三个列表动态生成实验组合
                for analysis_option in ANALYSIS_MATERIALS:
                    for video_option in VIDEO_MATERIALS:
                        for hint_option in HINT_MATERIALS:
                            with_analysis = (analysis_option == "with_analysis")
                            with_video = (video_option == "with_video")
                            with_hint = (hint_option == "with_hint")

                            # if with_video and not config.get("supports_video"):
                            #     continue

                            all_experiments.append((model_name, num_examples, with_analysis, with_video, with_hint))
    print(all_experiments)
    with ThreadPoolExecutor(max_workers=max_experiment_workers) as executor:
        future_to_exp = {
            executor.submit(run_single_experiment, task_item, model, num_ex, with_an, with_vid, with_hi, image_base_path, video_base_path, logger): (model, num_ex, with_an, with_vid, with_hi)
            for model, num_ex, with_an, with_vid, with_hi in all_experiments
        }

        for future in as_completed(future_to_exp):
            result = future.result()
            if result:
                task_item.update(result)

    logger.info(f"Task ID: {task_id} - All internal experiments finished.")
    return task_item


def process_task_wrapper(task_item, models_to_test, image_base_path, video_base_path, temp_log_dir, max_experiment_workers, max_examples):
    task_id = task_item.get('id', 'N/A')
    thread_id = threading.get_ident()
    thread_log_path = os.path.join(temp_log_dir, f"task_{task_id}_thread_{thread_id}.log")

    thread_logger = logging.getLogger(f"thread_{thread_id}")
    thread_logger.setLevel(logging.INFO)

    if thread_logger.hasHandlers():
        thread_logger.handlers.clear()

    thread_file_handler = logging.FileHandler(thread_log_path, mode='w', encoding='utf-8')
    thread_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    thread_file_handler.setFormatter(thread_formatter)
    thread_logger.addHandler(thread_file_handler)

    try:
        return run_all_experiments_for_task(task_item, models_to_test, image_base_path, video_base_path, thread_logger, max_experiment_workers, max_examples)
    finally:
        thread_file_handler.close()
        thread_logger.removeHandler(thread_file_handler)

def _run_single_model_test(model_name, config, image_path, video_path):
    results = {}
    failures = []

    with log_lock:
        main_logger.info(f"\n--- 正在测试模型: {model_name} ---")

    with log_lock:
        main_logger.info(f"  [{model_name}] 正在进行纯文本对话测试...")
    text_content = [{"type": "text", "text": "Who are you?"}, {"type": "text", "text": "Introduce yourself."}]
    response = gpt_und(text_content, model_name=model_name)
    if response and "GPT_API_ERROR" not in response:
        results["Text"] = "✅ SUCCESS"
        with log_lock: main_logger.info(f"  [{model_name}] ✅ SUCCESS: 模型响应 -> {response.strip()}")
    else:
        results["Text"] = "❌ FAILED"
        failures.append("Text")
        with log_lock: main_logger.error(f"  [{model_name}] ❌ FAILED: {response}")

    if config.get("supports_multimodal"):
        with log_lock: main_logger.info(f"  [{model_name}] 正在进行多模态(图像+文本)对话测试...")
        if not os.path.exists(image_path):
            results["Multimodal"] = "⚠️ SKIPPED (Image not found)"
            with log_lock: main_logger.warning(f"  [{model_name}] ⚠️ SKIPPED: 测试图片 '{image_path}' 不存在。")
        else:
            multimodal_content = [{"type": "text", "text": "Introduce this image."}, {"type": "image", "path": image_path}]
            response = gpt_und(multimodal_content, model_name=model_name)
            if response and "GPT_API_ERROR" not in response:
                results["Multimodal"] = "✅ SUCCESS"
                with log_lock: main_logger.info(f"  [{model_name}] ✅ SUCCESS: 模型响应 -> {response.strip()}")
            else:
                results["Multimodal"] = "❌ FAILED"
                failures.append("Multimodal")
                with log_lock: main_logger.error(f"  [{model_name}] ❌ FAILED: {response}")
    else:
        results["Multimodal"] = "⚪ SKIPPED (Not supported)"
        with log_lock: main_logger.info(f"  [{model_name}] 跳过: 模型不支持多模态输入。")

    if config.get("supports_video"):
        with log_lock: main_logger.info(f"  [{model_name}] 正在进行视频+文本对话测试...")
        if not os.path.exists(video_path):
            results["Video"] = "⚠️ SKIPPED (Video not found)"
            with log_lock: main_logger.warning(f"  [{model_name}] ⚠️ SKIPPED: 测试视频 '{video_path}' 不存在。")
        else:
            video_content = [{"type": "text", "text": "What is happening in this video?"}, {"type": "video", "path": video_path}]
            response = gpt_und(video_content, model_name=model_name)
            if response and "GPT_API_ERROR" not in response:
                results["Video"] = "✅ SUCCESS"
                with log_lock: main_logger.info(f"  [{model_name}] ✅ SUCCESS: 模型响应 -> {response.strip()}")
            else:
                results["Video"] = "❌ FAILED"
                failures.append("Video")
                with log_lock: main_logger.error(f"  [{model_name}] ❌ FAILED: {response}")
    else:
        results["Video"] = "⚪ SKIPPED (Not supported)"
        with log_lock: main_logger.info(f"  [{model_name}] 跳过: 模型不支持视频输入。")

    return model_name, results, failures

def test_model_availability(models_to_run):
    test_image_path = "utils/huitailang.jpg"
    test_video_path = "video_downloads/750.mp4"

    # ✅ 从 MODEL_CONFIGS 中选取对应模型配置
    selected_model_configs = {
        name: MODEL_CONFIGS[name]
        for name in models_to_run
        if name in MODEL_CONFIGS
    }

    if not selected_model_configs:
        main_logger.warning("未找到任何匹配模型，请检查 models_to_run 是否和 MODEL_CONFIGS 中模型名称一致。")
        return

    all_results = {}
    all_failures = {}

    main_logger.info("\n" + "="*70)
    main_logger.info(" " * 25 + "开始并行模型可用性测试" + " " * 25)
    main_logger.info("="*70)

    if not os.path.exists(test_image_path):
        main_logger.warning(f"注意: 全局测试图片 '{test_image_path}' 不存在，多模态测试将被跳过。")
    if not os.path.exists(test_video_path):
        main_logger.warning(f"注意: 全局测试视频 '{test_video_path}' 不存在，视频测试将被跳过。")

    with ThreadPoolExecutor(max_workers=len(selected_model_configs)) as executor:
        future_to_model = {
            executor.submit(_run_single_model_test, name, conf, test_image_path, test_video_path): name
            for name, conf in selected_model_configs.items()
        }

        for future in tqdm(as_completed(future_to_model), total=len(selected_model_configs), desc="Testing Models"):
            try:
                model_name, results, failures = future.result()
                all_results[model_name] = results
                if failures:
                    all_failures[model_name] = failures
            except Exception as e:
                model_name = future_to_model[future]
                main_logger.error(f"测试模型 '{model_name}' 时发生意外错误: {e}", exc_info=True)

    main_logger.info("\n" + "="*70)
    main_logger.info(" " * 28 + "模型可用性测试总结" + " " * 28)
    main_logger.info("="*70)

    if not all_failures:
        main_logger.info("🎉 恭喜！所有配置的模型和其声明的功能均测试通过！")
    else:
        main_logger.warning("测试发现以下模型的部分功能不可用:")
        for model, failed_features in all_failures.items():
            main_logger.warning(f"  - 模型 '{model}' | 失败的功能: {', '.join(failed_features)}")

    main_logger.info("\n--- 详细测试结果 ---")
    for model, results in sorted(all_results.items()):
        main_logger.info(f"  - {model}:")
        for feature, status in results.items():
            main_logger.info(f"    - {feature}: {status}")
    main_logger.info("="*70)



def test_single_case(content, model_name):
    """
    对给定的 content 列表和模型名称执行一次单独的测试。
    """
    main_logger.info("\n" + "="*70)
    main_logger.info(f" " * 25 + f"开始对模型 '{model_name}' 进行单例测试" + " " * 25)
    main_logger.info("="*70)

    main_logger.info(f"--- 调用 gpt_und 函数 ---")
    response = gpt_und(content, model_name=model_name)

    main_logger.info(f"\n--- 模型原始响应 ---")
    main_logger.info(response)

    main_logger.info(f"\n--- 提取的答案 ---")
    answer = extract_answer(response)
    main_logger.info(answer if answer else "未能提取到有效答案 (A/B/C/D)")


if __name__ == "__main__":
    # --- 全局可配置参数 ---

    # --- 运行模式选择 ---
    mode = "run_experiments"
    # mode = "test_availability"
    # mode = "test_single_case" # 新增模式

    # --- 文件路径 ---
    # input_json_path = "merged_bench.json"
    # output_json_path = "merged_bench_result.json"
    # input_json_path = "Bench/final_bench_2_extract.json"
    # output_json_path = "Bench/final_bench_2_extract_result.json"
    input_json_path = "Bench/test_math.json"
    output_json_path = "Bench/test_math_result.json"
    image_directory = "Bench/bench_pic"
    video_directory = "Bench/bench_video"
    log_file_path = "exp_prompt_log.log"

    # --- 模型选择 ---
    models_to_run = [
        "example-model",
    ]

    # --- 并发与重试控制参数 ---
    MAX_TASK_WORKERS = 8
    MAX_EXPERIMENT_WORKERS = 64
    MAX_RETRIES = 1
    RETRY_DELAY_BASE_SECONDS = 1
    MAX_EXAMPLES = 1

    # 【核心修改】: 使用三个列表精确控制实验组合
    ANALYSIS_MATERIALS = ["with_analysis"]
    # ANALYSIS_MATERIALS = ["with_analysis", "no_analysis"]
    VIDEO_MATERIALS = ["no_video"]
    # VIDEO_MATERIALS = ["with_video", "no_video"]
    # HINT_MATERIALS = ["no_hint"]
    HINT_MATERIALS = ["with_hint", "no_hint"]

    # --------------------------------------------------------------------
    if mode == "test_availability":
        test_model_availability(models_to_run)

    elif mode == "test_single_case":
        for test_model in models_to_run:

            test_content = []
            test_single_case(test_content, test_model)

    elif mode == "run_experiments":
        TEMP_LOG_DIR = "temp_logs"
        main_logger.info("="*30 + " Experiment Script Start " + "="*30)
        main_logger.info(f"Enabled analysis materials: {ANALYSIS_MATERIALS}")
        main_logger.info(f"Enabled video materials: {VIDEO_MATERIALS}")
        main_logger.info(f"Enabled hint materials: {HINT_MATERIALS}")
        main_logger.info(f"Max examples per task: {MAX_EXAMPLES}")

        if not os.path.exists(TEMP_LOG_DIR): os.makedirs(TEMP_LOG_DIR)

        if os.path.exists(output_json_path):
            main_logger.info(f"Found existing results file. Loading tasks from: '{output_json_path}'")
            input_path = output_json_path
        elif os.path.exists(input_json_path):
            main_logger.info(f"No results file found. Loading initial tasks from: '{input_json_path}'")
            input_path = input_json_path
        else:
            main_logger.error(f"Input file not found: '{input_json_path}' or '{output_json_path}'")
            input_path = None

        if input_path:
            with open(input_path, 'r', encoding='utf-8') as f:
                all_tasks = json.load(f)
            main_logger.info(f"Loaded {len(all_tasks)} tasks.")

            updated_tasks = []
            with ThreadPoolExecutor(max_workers=MAX_TASK_WORKERS) as executor:
                main_logger.info(f"Starting outer ThreadPoolExecutor with {MAX_TASK_WORKERS} workers for tasks.")
                futures = {executor.submit(process_task_wrapper, task, models_to_run, image_directory, video_directory, TEMP_LOG_DIR, MAX_EXPERIMENT_WORKERS, MAX_EXAMPLES): task for task in all_tasks}

                for future in tqdm(as_completed(futures), total=len(all_tasks), desc="Processing Tasks"):
                    try:
                        updated_task = future.result()
                        updated_tasks.append(updated_task)
                    except Exception as e:
                        original_task = futures[future]
                        task_id = original_task.get('id', 'N/A')
                        main_logger.error(f"Task ID: {task_id} generated an exception in its thread: {e}", exc_info=True)

            main_logger.info(f"All tasks processed. Saving {len(updated_tasks)} results to '{output_json_path}'")
            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(updated_tasks, f, ensure_ascii=False, indent=4)

            main_logger.info(f"Merging temporary logs into '{log_file_path}'...")
            with open(log_file_path, 'w', encoding='utf-8') as main_log_file:
                temp_log_files = sorted(os.listdir(TEMP_LOG_DIR))
                for temp_log_name in temp_log_files:
                    temp_log_path = os.path.join(TEMP_LOG_DIR, temp_log_name)
                    try:
                        with open(temp_log_path, 'r', encoding='utf-8') as temp_log_file:
                            main_log_file.write(f"--- Log from {temp_log_name} ---\n")
                            main_log_file.write(temp_log_file.read())
                            main_log_file.write("\n" + "-"*80 + "\n\n")
                    except Exception as e:
                        main_logger.error(f"Failed to read or write log file {temp_log_name}: {e}")

            shutil.rmtree(TEMP_LOG_DIR)
            main_logger.info(f"Temporary log directory '{TEMP_LOG_DIR}' has been removed.")

            main_logger.info("="*30 + " Experiment Script End " + "="*30)
    else:
        main_logger.error(f"无效的运行模式: '{mode}'。请在 'run_experiments' 或 'test_availability' 中选择")
