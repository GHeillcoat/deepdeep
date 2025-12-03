import os
import json
import base64
import wasmtime
import numpy as np
import logging
from typing import Dict, Any

# --- DeepSeek PoW 求解器模块 ---

# 设置 WASM 文件的路径
WASM_PATH = os.path.join(os.path.dirname(__file__), "wasm", "sha3_wasm_bg.7b9ca65ddd.wasm")

class DeepSeekHash:
    """
    通过与 WebAssembly (WASM) 模块交互来处理哈希计算。
    """
    def __init__(self):
        self.instance = None
        self.memory = None
        self.store = None
        self.exports = None
        logging.debug("DeepSeekHash 实例已创建。")

    def init(self, wasm_path: str):
        """
        初始化 WASM 引擎，加载模块，并设置内存和导出的函数。
        """
        logging.info(f"正在从路径加载 WASM 模块: {wasm_path}")
        if not os.path.exists(wasm_path):
            logging.error(f"WASM 文件未找到: {wasm_path}")
            raise FileNotFoundError(f"WASM file not found at {wasm_path}")

        engine = wasmtime.Engine()
        
        with open(wasm_path, 'rb') as f:
            wasm_bytes = f.read()
            
        module = wasmtime.Module(engine, wasm_bytes)
        
        self.store = wasmtime.Store(engine)
        linker = wasmtime.Linker(engine)
        linker.define_wasi()
        
        self.instance = linker.instantiate(self.store, module)
        self.exports = self.instance.exports(self.store)
        self.memory = self.exports["memory"]
        logging.info("WASM 模块初始化成功。")
        
        return self
    
    def _write_to_memory(self, text: str) -> tuple[int, int]:
        """
        将 Python 字符串写入 WASM 模块的内存中。
        返回指向内存地址的指针和字符串长度。
        """
        encoded = text.encode('utf-8')
        length = len(encoded)
        
        malloc_func = self.exports["__wbindgen_export_0"] # 对应 __wbindgen_malloc
        ptr = malloc_func(self.store, length, 1)

        memory_view = self.memory.data_ptr(self.store)
        for i, byte in enumerate(encoded):
            memory_view[ptr + i] = byte
            
        logging.debug(f"已将 {len(encoded)} 字节写入 WASM 内存地址 {ptr}。")
        return ptr, length

    def calculate_hash(self, algorithm: str, challenge: str, salt: str,
                       difficulty: int, expire_at: int) -> float:
        """
        调用 WASM 模块中的 `wasm_solve` 函数来计算哈希值（答案）。
        """
        prefix = f"{salt}_{expire_at}_"
        logging.debug(f"使用前缀 '{prefix}' 和难度 {difficulty} 计算哈希。")
        
        add_to_stack_pointer_func = self.exports["__wbindgen_add_to_stack_pointer"]
        retptr = add_to_stack_pointer_func(self.store, -16)

        try:
            challenge_ptr, challenge_len = self._write_to_memory(challenge)
            prefix_ptr, prefix_len = self._write_to_memory(prefix)
            
            wasm_solve_func = self.exports["wasm_solve"]
            wasm_solve_func(
                self.store,
                retptr,
                challenge_ptr,
                challenge_len,
                prefix_ptr,
                prefix_len,
                float(difficulty)
            )

            memory_view = self.memory.data_ptr(self.store)
            status = int.from_bytes(bytes(memory_view[retptr:retptr + 4]), byteorder='little', signed=True)

            if status == 0:
                logging.warning("WASM 求解器未能找到答案。")
                return None

            value_bytes = bytes(memory_view[retptr + 8:retptr + 16])
            value = np.frombuffer(value_bytes, dtype=np.float64)[0]
            
            logging.info(f"WASM 求解器找到答案: {int(value)}")
            return int(value)

        finally:
            add_to_stack_pointer_func(self.store, 16)

class DeepSeekPOW:
    """
    提供一个高级接口来解决完整的 PoW 挑战。
    """
    def __init__(self):
        logging.debug("初始化 DeepSeekPOW 求解器。")
        self.hasher = DeepSeekHash().init(WASM_PATH)
    
    def solve_challenge(self, config: Dict[str, Any]) -> str:
        """
        解决一个工作量证明挑战，并返回编码后的响应。
        """
        logging.info("开始解决 PoW 挑战。")
        answer = self.hasher.calculate_hash(
            config['algorithm'],
            config['challenge'],
            config['salt'],
            config['difficulty'],
            config['expire_at']
        )
        
        if answer is None:
            logging.error("无法解决 PoW 挑战。")
            raise Exception("Failed to solve PoW challenge.")

        result = {
            'algorithm': config['algorithm'],
            'challenge': config['challenge'],
            'salt': config['salt'],
            'answer': answer,
            'signature': config['signature'],
            'target_path': config['target_path']
        }
        
        encoded_result = base64.b64encode(json.dumps(result).encode()).decode()
        logging.info("PoW 挑战已解决，响应已编码。")
        return encoded_result