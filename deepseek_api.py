import logging
import queue
import threading
from typing import Dict, Iterator

from curl_cffi.requests import RequestsError, Session

# --- DeepSeek API 客户端模块 ---


class DeepSeekClient:
    """
    用于与 DeepSeek API 交互的客户端。
    """

    def __init__(self, auth_token: str, cookie: str):
        """
        初始化客户端。

        :param auth_token: 授权令牌 (Bearer Token)。
        :param cookie: 用于请求的 Cookie。
        """
        self.base_url = "https://chat.deepseek.com/api/v0"
        self.session = Session()
        self.session.headers.update(
            {
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8,en-GB;q=0.7,en-US;q=0.6",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Origin": "https://chat.deepseek.com",
                "Pragma": "no-cache",
                "Referer": "https://chat.deepseek.com/",
                "Sec-Fetch-Dest": "empty",
                "Sec-Fetch-Mode": "cors",
                "Sec-Fetch-Site": "same-origin",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36 Edg/142.0.0.0",
                "accept": "*/*",
                "authorization": f"Bearer {auth_token}",
                "content-type": "application/json",
                "Cookie": cookie,
            }
        )
        logging.info("DeepSeekClient 初始化成功。")

    def get_pow_challenge(self) -> Dict:
        """
        从 DeepSeek API 获取工作量证明（PoW）挑战。
        """
        url = f"{self.base_url}/chat/create_pow_challenge"
        data = {"target_path": "/api/v0/chat/completion"}

        logging.info(f"正在从 {url} 获取 PoW 挑战。")
        response = self.session.post(
            url, json=data, verify=False, impersonate="chrome120"
        )
        response.raise_for_status()
        logging.info("成功获取 PoW 挑战。")
        return response.json()

    def create_chat_session(self) -> Dict:
        """
        创建一个新的聊天会话。
        """
        url = f"{self.base_url}/chat_session/create"
        logging.info(f"正在创建新的聊天会话: {url}")
        response = self.session.post(
            url, json={}, verify=False, impersonate="chrome120"
        )
        response.raise_for_status()
        session_data = response.json()
        logging.info(f"成功创建聊天会话: {session_data}")
        return session_data

    def chat_completion(self, data: Dict, pow_response: str = None) -> Iterator[str]:
        """
        向 DeepSeek API 发送最终的聊天完成请求，并以流式方式返回解码后的行。
        使用线程和队列来桥接 curl_cffi 的回调式流与生成器模式。
        """
        url = f"{self.base_url}/chat/completion"

        headers = self.session.headers.copy()
        if pow_response:
            headers["x-ds-pow-response"] = pow_response

        logging.info(f"正在向 {url} 发送聊天请求。")

        q = queue.Queue()

        def _content_callback(chunk: bytes):
            q.put(chunk)

        def _thread_target():
            try:
                response = self.session.post(
                    url,
                    headers=headers,
                    json=data,
                    verify=False,
                    impersonate="chrome120",
                    content_callback=_content_callback,
                    timeout=None,
                )
                response.raise_for_status()
                logging.info("成功发送聊天请求，开始接收流式响应。")
            except Exception as e:
                logging.error(f"HTTP 请求线程出错: {e}")
            finally:
                q.put(None)

        threading.Thread(target=_thread_target).start()

        buffer = b""
        while True:
            chunk = q.get()
            if chunk is None:
                break

            buffer += chunk
            lines = buffer.split(b"\n")
            buffer = lines.pop()

            for line in lines:
                if line:
                    yield line.decode("utf-8", errors="replace")

        if buffer:
            yield buffer.decode("utf-8", errors="replace")
