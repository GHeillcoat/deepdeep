import datetime
import json
import logging
import secrets

from curl_cffi.requests import RequestsError

from deepseek_api import DeepSeekClient
from pow_solver import DeepSeekPOW


def generate_client_stream_id():
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    random_hex = secrets.token_hex(8)
    return f"{date_str}-{random_hex}"


def main():
    """
    主函数，协调一个交互式的 DeepSeek 聊天会话。
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    # 从deepseek.com获取
    auth_token = "xxx"
    cookie = "xxx"

    try:
        client = DeepSeekClient(auth_token=auth_token, cookie=cookie)
        pow_solver = DeepSeekPOW()

        logging.info("正在创建新的聊天会话...")
        session_response = client.create_chat_session()
        chat_session_id = session_response.get("data", {}).get("biz_data", {}).get("id")
        if not chat_session_id:
            logging.error(f"无法从响应中获取 chat_session_id: {session_response}")
            return
        logging.info(f"聊天会话创建成功，ID: {chat_session_id}")

        parent_message_id = None

        while True:
            prompt = input("\n请输入您的问题 (或输入 'exit' 退出, 'new' 开始新对话): ")
            if prompt.lower() == "exit":
                break
            if prompt.lower() == "new":
                logging.info("正在创建新的聊天会话...")
                session_response = client.create_chat_session()
                chat_session_id = (
                    session_response.get("data", {}).get("biz_data", {}).get("id")
                )
                if not chat_session_id:
                    logging.error(
                        f"无法从响应中获取 chat_session_id: {session_response}"
                    )
                    continue
                logging.info(f"新的聊天会话创建成功，ID: {chat_session_id}")
                parent_message_id = None
                continue

            logging.info("正在获取 PoW 挑战...")
            challenge_response = client.get_pow_challenge()
            challenge_config = challenge_response["data"]["biz_data"]["challenge"]
            challenge_config["target_path"] = "/api/v0/chat/completion"

            logging.info("正在解决 PoW 挑战...")
            x_ds_pow_response = pow_solver.solve_challenge(challenge_config)
            chat_data = {
                "chat_session_id": chat_session_id,
                "parent_message_id": parent_message_id,
                "prompt": prompt,
                "ref_file_ids": [],
                "thinking_enabled": True,
                "search_enabled": True,
                "client_stream_id": generate_client_stream_id(),
            }

            print("\n--- DeepSeek API 响应 ---")
            next_parent_message_id = None
            for line in client.chat_completion(
                data=chat_data, pow_response=x_ds_pow_response
            ):
                print(line)
                if line.startswith("event: ready"):
                    pass
                elif line.startswith("data:"):
                    try:
                        data_json = json.loads(line[len("data: ") :])
                        if data_json.get("response_message_id"):
                            next_parent_message_id = data_json.get(
                                "response_message_id"
                            )
                    except json.JSONDecodeError:
                        continue

            if next_parent_message_id:
                parent_message_id = next_parent_message_id
                logging.info(
                    f"上下文已更新, 下一次请求的 parent_message_id 为: {parent_message_id}"
                )

            print("--- 响应结束 ---")

    except RequestsError as e:
        logging.error(f"API 请求发生错误: {e}")
    except FileNotFoundError as e:
        logging.error(f"文件未找到错误: {e}")
    except Exception as e:
        logging.error(f"发生未知错误: {e}")


if __name__ == "__main__":
    main()
