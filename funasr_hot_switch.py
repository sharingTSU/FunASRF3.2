#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
FunASR 模型热切换控制台程序
功能：
1. 启动时加载默认的FunASR实时模型（中文）
2. 运行中通过键盘输入命令动态切换模型
3. 支持麦克风输入，流式识别
4. 模型切换过程中语音不中断
5. 稳定的命令输入环境，不会被识别结果干扰
"""

import os
import sys
import gc
import time
import threading
import queue
from typing import Dict, Optional, Callable, List
from dataclasses import dataclass

import torch
import numpy as np

try:
    import pyaudio
except ImportError:
    print("错误: 请安装 pyaudio 库")
    print("Windows: pip install pyaudio")
    print("如果安装失败，可以尝试: pip install pipwin && pipwin install pyaudio")
    sys.exit(1)

try:
    from funasr import AutoModel
except ImportError:
    print("错误: 请安装 funasr 库")
    print("pip install funasr")
    sys.exit(1)

try:
    import msvcrt
    HAS_MSVCRT = True
except ImportError:
    HAS_MSVCRT = False


@dataclass
class ModelConfig:
    """模型配置类"""
    name: str
    model_id: str
    description: str
    language: str = "中文"
    is_streaming: bool = True
    chunk_size: list = None
    encoder_chunk_look_back: int = 4
    decoder_chunk_look_back: int = 1


class OutputManager:
    """
    输出管理器，负责管理控制台输出
    确保命令输入时不会被识别结果干扰
    """
    
    def __init__(self):
        self._output_lock = threading.Lock()
        self._in_command_mode = False
        self._command_buffer = ""
        self._pending_outputs: List[str] = []
        self._last_partial_len = 0
    
    def enter_command_mode(self):
        """进入命令模式"""
        with self._output_lock:
            self._in_command_mode = True
            self._command_buffer = ""
            
            if self._last_partial_len > 0:
                print(f"\r{' ' * (self._last_partial_len + 10)}", end="", flush=True)
                self._last_partial_len = 0
            
            print("\r[命令] ", end="", flush=True)
    
    def exit_command_mode(self, execute: bool = False) -> str:
        """
        退出命令模式
        Args:
            execute: 是否执行命令
        Returns:
            str: 输入的命令（如果execute为True）
        """
        with self._output_lock:
            command = self._command_buffer if execute else ""
            self._in_command_mode = False
            self._command_buffer = ""
            
            print("\r" + " " * 50 + "\r", end="", flush=True)
            
            if self._pending_outputs:
                for output in self._pending_outputs:
                    print(output)
                self._pending_outputs = []
            
            return command
    
    def is_in_command_mode(self) -> bool:
        """检查是否在命令模式"""
        return self._in_command_mode
    
    def add_command_char(self, char: str) -> str:
        """
        向命令缓冲区添加字符
        Args:
            char: 要添加的字符
        Returns:
            str: 当前的命令缓冲区内容
        """
        with self._output_lock:
            if char == '\b' or char == '\x7f':
                if self._command_buffer:
                    self._command_buffer = self._command_buffer[:-1]
                    print(f"\r[命令] {self._command_buffer} \b", end="", flush=True)
            elif char == '\r' or char == '\n':
                pass
            else:
                self._command_buffer += char
                print(char, end="", flush=True)
            
            return self._command_buffer
    
    def get_command_buffer(self) -> str:
        """获取当前命令缓冲区"""
        return self._command_buffer
    
    def print_message(self, message: str, end: str = "\n"):
        """
        打印普通消息
        Args:
            message: 消息内容
            end: 结束符
        """
        with self._output_lock:
            if self._in_command_mode:
                self._pending_outputs.append(message + (end if end != "\n" else ""))
            else:
                if self._last_partial_len > 0:
                    print(f"\r{' ' * (self._last_partial_len + 10)}", end="", flush=True)
                    print(f"\r{message}", end=end, flush=True)
                    self._last_partial_len = 0
                else:
                    print(message, end=end, flush=True)
    
    def print_partial(self, message: str):
        """
        打印中间结果（不换行）
        Args:
            message: 消息内容
        """
        with self._output_lock:
            if self._in_command_mode:
                return
            
            if self._last_partial_len > 0:
                print(f"\r{' ' * (self._last_partial_len + 10)}", end="", flush=True)
            
            print(f"\r{message}", end="", flush=True)
            self._last_partial_len = len(message)


class ModelManager:
    """模型管理器，负责动态加载、卸载和切换模型"""
    
    PRESET_MODELS = {
        "chinese": ModelConfig(
            name="chinese",
            model_id="damo/speech_paraformer_asr_nat-zh-cn-16k-common-vocab8404-online",
            description="中文流式识别模型 (Paraformer，支持中英文)",
            language="中文",
            is_streaming=True,
            chunk_size=[0, 10, 5],
            encoder_chunk_look_back=4,
            decoder_chunk_look_back=1
        ),
        "chinese-large": ModelConfig(
            name="chinese-large",
            model_id="damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online",
            description="中文大模型流式识别 (Paraformer-large，支持中英文)",
            language="中文",
            is_streaming=True,
            chunk_size=[0, 10, 5],
            encoder_chunk_look_back=4,
            decoder_chunk_look_back=1
        ),
        "english": ModelConfig(
            name="english",
            model_id="damo/speech_UniASR_asr_2pass-en-16k-common-vocab1080-tensorflow1-online",
            description="英文流式识别模型 (UniASR)",
            language="英文",
            is_streaming=True,
            chunk_size=[0, 10, 5],
            encoder_chunk_look_back=4,
            decoder_chunk_look_back=1
        ),
        "japanese": ModelConfig(
            name="japanese",
            model_id="damo/speech_UniASR_asr_2pass-ja-16k-common-vocab93-tensorflow1-online",
            description="日语流式识别模型 (UniASR)",
            language="日语",
            is_streaming=True,
            chunk_size=[0, 10, 5],
            encoder_chunk_look_back=4,
            decoder_chunk_look_back=1
        ),
        "korean": ModelConfig(
            name="korean",
            model_id="damo/speech_UniASR_asr_2pass-ko-16k-common-vocab6400-tensorflow1-online",
            description="韩语流式识别模型 (UniASR)",
            language="韩语",
            is_streaming=True,
            chunk_size=[0, 10, 5],
            encoder_chunk_look_back=4,
            decoder_chunk_look_back=1
        ),
        "cantonese": ModelConfig(
            name="cantonese",
            model_id="damo/speech_UniASR_asr_2pass-cantonese-CHS-16k-common-vocab1468-tensorflow1-online",
            description="粤语流式识别模型 (UniASR，简体中文输出)",
            language="粤语",
            is_streaming=True,
            chunk_size=[0, 10, 5],
            encoder_chunk_look_back=4,
            decoder_chunk_look_back=1
        ),
        "funasr-nano": ModelConfig(
            name="funasr-nano",
            model_id="FunAudioLLM/Fun-ASR-Nano-2512",
            description="Fun-ASR-Nano 多语言模型 (支持31种语言)",
            language="多语言",
            is_streaming=True,
            chunk_size=[0, 10, 5],
            encoder_chunk_look_back=4,
            decoder_chunk_look_back=1
        ),
        "sensevoice": ModelConfig(
            name="sensevoice",
            model_id="damo/SenseVoiceSmall",
            description="SenseVoice 多语言语音识别模型 (支持中、英、日、韩、粤)",
            language="多语言",
            is_streaming=False,
            chunk_size=[0, 10, 5],
            encoder_chunk_look_back=4,
            decoder_chunk_look_back=1
        ),
    }
    
    def __init__(self, output_manager: OutputManager, device: str = None):
        self.output_manager = output_manager
        self.current_model: Optional[AutoModel] = None
        self.current_config: Optional[ModelConfig] = None
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._model_lock = threading.Lock()
        self._switch_in_progress = False
        
    def list_models(self) -> Dict[str, ModelConfig]:
        """返回所有预设模型"""
        return self.PRESET_MODELS
    
    def get_model_info(self, model_name: str) -> Optional[ModelConfig]:
        """获取指定模型的配置信息"""
        return self.PRESET_MODELS.get(model_name)
    
    def load_model(self, model_name: str) -> bool:
        """
        加载指定模型
        Args:
            model_name: 模型名称（来自PRESET_MODELS的键）
        Returns:
            bool: 是否加载成功
        """
        config = self.get_model_info(model_name)
        if config is None:
            self.output_manager.print_message(f"错误: 未找到模型 '{model_name}'")
            return False
        
        self.output_manager.print_message(f"\n[模型管理器] 正在加载模型: {config.name}")
        self.output_manager.print_message(f"[模型管理器] 模型描述: {config.description}")
        self.output_manager.print_message(f"[模型管理器] 设备: {self.device}")
        
        try:
            start_time = time.time()
            
            if config.name == "funasr-nano":
                model = AutoModel(
                    model=config.model_id,
                    trust_remote_code=True,
                    device=self.device,
                    hub="ms",
                    disable_pbar=True,
                    disable_log=True,
                )
            elif config.name == "sensevoice":
                model = AutoModel(
                    model=config.model_id,
                    device=self.device,
                    disable_pbar=True,
                    disable_log=True,
                )
            else:
                model = AutoModel(
                    model=config.model_id,
                    device=self.device,
                    disable_pbar=True,
                    disable_log=True,
                )
            
            load_time = time.time() - start_time
            self.output_manager.print_message(f"[模型管理器] 模型加载完成，耗时: {load_time:.2f}秒")
            
            with self._model_lock:
                self.current_model = model
                self.current_config = config
            
            return True
            
        except Exception as e:
            self.output_manager.print_message(f"[模型管理器] 加载模型失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def unload_model(self) -> bool:
        """
        卸载当前模型
        Returns:
            bool: 是否卸载成功
        """
        with self._model_lock:
            if self.current_model is None:
                self.output_manager.print_message("[模型管理器] 没有已加载的模型")
                return True
            
            self.output_manager.print_message(f"[模型管理器] 正在卸载模型: {self.current_config.name}")
            
            try:
                del self.current_model
                self.current_model = None
                self.current_config = None
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                gc.collect()
                
                self.output_manager.print_message("[模型管理器] 模型卸载完成")
                return True
                
            except Exception as e:
                self.output_manager.print_message(f"[模型管理器] 卸载模型失败: {e}")
                return False
    
    def switch_model(self, model_name: str) -> bool:
        """
        切换到指定模型
        Args:
            model_name: 目标模型名称
        Returns:
            bool: 是否切换成功
        """
        if self._switch_in_progress:
            self.output_manager.print_message("[模型管理器] 模型切换正在进行中，请稍候...")
            return False
        
        self._switch_in_progress = True
        
        try:
            current_name = self.current_config.name if self.current_config else "无"
            self.output_manager.print_message(f"\n[模型管理器] 开始切换模型: {current_name} -> {model_name}")
            
            config = self.get_model_info(model_name)
            if config is None:
                self.output_manager.print_message(f"[模型管理器] 错误: 未找到模型 '{model_name}'")
                return False
            
            self.output_manager.print_message("[模型管理器] 步骤1: 卸载当前模型...")
            self.unload_model()
            
            self.output_manager.print_message("[模型管理器] 步骤2: 加载新模型...")
            success = self.load_model(model_name)
            
            if success:
                self.output_manager.print_message(f"[模型管理器] 模型切换成功: {model_name}")
            else:
                self.output_manager.print_message(f"[模型管理器] 模型切换失败")
            
            return success
            
        finally:
            self._switch_in_progress = False
    
    def get_current_model(self) -> Optional[AutoModel]:
        """获取当前模型（线程安全）"""
        with self._model_lock:
            return self.current_model
    
    def get_current_config(self) -> Optional[ModelConfig]:
        """获取当前模型配置（线程安全）"""
        with self._model_lock:
            return self.current_config
    
    def is_switching(self) -> bool:
        """检查是否正在进行模型切换"""
        return self._switch_in_progress


class AudioRecorder:
    """音频录制器，负责从麦克风采集音频数据"""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        format: int = pyaudio.paFloat32,
        chunk_size: int = 960,
    ):
        """
        初始化音频录制器
        Args:
            sample_rate: 采样率，默认16000Hz（FunASR要求）
            channels: 声道数，默认1（单声道）
            format: 采样格式，默认paFloat32
            chunk_size: 每次读取的帧数，默认960（60ms）
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.format = format
        self.chunk_size = chunk_size
        
        self._pyaudio = None
        self._stream = None
        self._is_recording = False
        self._audio_queue = queue.Queue()
        self._record_thread = None
        
    def start(self) -> bool:
        """
        开始录音
        Returns:
            bool: 是否成功启动
        """
        try:
            self._pyaudio = pyaudio.PyAudio()
            
            self._stream = self._pyaudio.open(
                rate=self.sample_rate,
                channels=self.channels,
                format=self.format,
                input=True,
                frames_per_buffer=self.chunk_size,
            )
            
            self._is_recording = True
            self._record_thread = threading.Thread(target=self._record_loop, daemon=True)
            self._record_thread.start()
            
            return True
            
        except Exception as e:
            print(f"[音频录制器] 启动失败: {e}")
            return False
    
    def stop(self):
        """停止录音"""
        self._is_recording = False
        
        if self._record_thread:
            self._record_thread.join(timeout=2.0)
        
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        
        if self._pyaudio:
            self._pyaudio.terminate()
        
    def _record_loop(self):
        """录音循环，在后台线程中运行"""
        while self._is_recording:
            try:
                data = self._stream.read(self.chunk_size, exception_on_overflow=False)
                
                if self.format == pyaudio.paFloat32:
                    audio_chunk = np.frombuffer(data, dtype=np.float32)
                else:
                    audio_chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                
                self._audio_queue.put(audio_chunk)
                
            except Exception:
                if self._is_recording:
                    pass
    
    def get_audio_chunk(self, timeout: float = 0.1) -> Optional[np.ndarray]:
        """
        获取音频数据块
        Args:
            timeout: 超时时间（秒）
        Returns:
            np.ndarray: 音频数据，None表示超时
        """
        try:
            return self._audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def has_audio(self) -> bool:
        """检查是否有音频数据待处理"""
        return not self._audio_queue.empty()


class ASRProcessor:
    """ASR处理器，负责流式语音识别"""
    
    SILENCE_THRESHOLD = 0.01
    SILENCE_DURATION_THRESHOLD = 1.0
    
    def __init__(
        self,
        model_manager: ModelManager,
        output_manager: OutputManager,
        result_callback: Optional[Callable[[str, bool], None]] = None,
    ):
        """
        初始化ASR处理器
        Args:
            model_manager: 模型管理器
            output_manager: 输出管理器
            result_callback: 结果回调函数，参数为(文本, 是否最终结果)
        """
        self.model_manager = model_manager
        self.output_manager = output_manager
        self.result_callback = result_callback
        
        self._is_running = False
        self._process_thread = None
        self._audio_buffer = []
        self._cache = {}
        self._partial_text = ""
        self._last_speech_time = 0.0
        self._silence_start_time = None
        self._sample_rate = 16000
        
        self._buffer_lock = threading.Lock()
        
    def start(self):
        """启动ASR处理线程"""
        self._is_running = True
        self._process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._process_thread.start()
        
    def stop(self):
        """停止ASR处理"""
        self._is_running = False
        
        if self._process_thread:
            self._process_thread.join(timeout=2.0)
        
    def add_audio(self, audio_chunk: np.ndarray):
        """
        添加音频数据到处理队列
        Args:
            audio_chunk: 音频数据块
        """
        with self._buffer_lock:
            self._audio_buffer.append(audio_chunk)
    
    def reset(self):
        """重置识别状态（模型切换时调用）"""
        with self._buffer_lock:
            self._cache = {}
            self._partial_text = ""
            self.output_manager.print_message("[ASR处理器] 识别状态已重置")
    
    def _process_loop(self):
        """处理循环，在后台线程中运行"""
        while self._is_running:
            try:
                with self._buffer_lock:
                    if not self._audio_buffer:
                        time.sleep(0.01)
                        continue
                    
                    audio_chunks = self._audio_buffer.copy()
                    self._audio_buffer = []
                
                if self.model_manager.is_switching():
                    time.sleep(0.1)
                    continue
                
                model = self.model_manager.get_current_model()
                config = self.model_manager.get_current_config()
                
                if model is None or config is None:
                    time.sleep(0.1)
                    continue
                
                combined_audio = np.concatenate(audio_chunks)
                
                self._process_audio_chunk(model, config, combined_audio)
                
            except Exception:
                time.sleep(0.1)
    
    def _detect_speech(self, audio: np.ndarray) -> bool:
        """
        检测音频中是否有语音活动
        Args:
            audio: 音频数据
        Returns:
            bool: 是否检测到语音
        """
        rms = np.sqrt(np.mean(audio ** 2))
        return rms > self.SILENCE_THRESHOLD
    
    def _process_audio_chunk(
        self,
        model: AutoModel,
        config: ModelConfig,
        audio: np.ndarray,
    ):
        """
        处理单个音频块
        Args:
            model: ASR模型
            config: 模型配置
            audio: 音频数据
        """
        try:
            current_time = time.time()
            has_speech = self._detect_speech(audio)
            
            if has_speech:
                self._last_speech_time = current_time
                if self._silence_start_time is not None:
                    self._silence_start_time = None
            
            if config.is_streaming:
                if config.name == "funasr-nano":
                    res = model.generate(
                        input=audio,
                        cache=self._cache,
                        batch_size=1,
                        language=config.language,
                        itn=True,
                    )
                else:
                    res = model.generate(
                        input=audio,
                        cache=self._cache,
                        is_final=False,
                        chunk_size=config.chunk_size,
                        encoder_chunk_look_back=config.encoder_chunk_look_back,
                        decoder_chunk_look_back=config.decoder_chunk_look_back,
                    )
                
                if res and len(res) > 0:
                    text = res[0].get("text", "")
                    if text and text != self._partial_text:
                        self._partial_text = text
                        if self.result_callback:
                            self.result_callback(text, False)
                
                if not has_speech and self._partial_text:
                    if self._silence_start_time is None:
                        self._silence_start_time = current_time
                    else:
                        silence_duration = current_time - self._silence_start_time
                        if silence_duration >= self.SILENCE_DURATION_THRESHOLD:
                            if self.result_callback and self._partial_text:
                                self.result_callback(self._partial_text, True)
                            self._partial_text = ""
                            self._cache = {}
                            self._silence_start_time = None
            
            else:
                if has_speech:
                    res = model.generate(
                        input=audio,
                        cache={},
                        batch_size=1,
                    )
                    
                    if res and len(res) > 0:
                        text = res[0].get("text", "")
                        if text:
                            if self.result_callback:
                                self.result_callback(text, True)
                        
        except Exception:
            pass


class CommandListener:
    """命令监听器，负责监听键盘输入命令"""
    
    def __init__(
        self,
        model_manager: ModelManager,
        asr_processor: ASRProcessor,
        audio_recorder: AudioRecorder,
        output_manager: OutputManager,
    ):
        """
        初始化命令监听器
        Args:
            model_manager: 模型管理器
            asr_processor: ASR处理器
            audio_recorder: 音频录制器
            output_manager: 输出管理器
        """
        self.model_manager = model_manager
        self.asr_processor = asr_processor
        self.audio_recorder = audio_recorder
        self.output_manager = output_manager
        
        self._is_listening = False
        self._listen_thread = None
        self._app_ref = None
        
    def set_app_ref(self, app):
        """设置应用引用"""
        self._app_ref = app
        
    def start(self):
        """启动命令监听线程"""
        self._is_listening = True
        self._listen_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._listen_thread.start()
        
    def stop(self):
        """停止命令监听"""
        self._is_listening = False
        
    def _listen_loop(self):
        """监听循环，在后台线程中运行"""
        if HAS_MSVCRT:
            self._listen_loop_windows()
        else:
            self._listen_loop_generic()
    
    def _listen_loop_windows(self):
        """Windows专用监听循环，使用msvcrt实现稳定的命令输入"""
        while self._is_listening:
            try:
                if msvcrt.kbhit():
                    char = msvcrt.getwch()
                    
                    if char == '/':
                        self.output_manager.enter_command_mode()
                        self._command_input_loop_windows()
                    else:
                        pass
                else:
                    time.sleep(0.01)
                    
            except Exception:
                time.sleep(0.1)
    
    def _command_input_loop_windows(self):
        """Windows命令输入循环"""
        while self._is_listening and self.output_manager.is_in_command_mode():
            try:
                if msvcrt.kbhit():
                    char = msvcrt.getwch()
                    
                    if char == '\r':
                        command = self.output_manager.exit_command_mode(execute=True)
                        if command:
                            self._process_command("/" + command)
                        break
                    
                    elif char == '\x1b':
                        self.output_manager.exit_command_mode(execute=False)
                        break
                    
                    elif char == '\b' or char == '\x7f':
                        self.output_manager.add_command_char('\b')
                    
                    else:
                        if len(char) == 1 and (char.isprintable() or char.isspace()):
                            self.output_manager.add_command_char(char)
                else:
                    time.sleep(0.01)
                    
            except Exception:
                time.sleep(0.01)
    
    def _listen_loop_generic(self):
        """通用监听循环（非Windows系统）"""
        while self._is_listening:
            try:
                if sys.stdin.isatty():
                    import select
                    if select.select([sys.stdin], [], [], 0.1)[0]:
                        line = sys.stdin.readline()
                        if line:
                            line = line.strip()
                            if line:
                                self._process_command(line)
                else:
                    time.sleep(0.1)
                    
            except Exception:
                time.sleep(0.1)
    
    def _process_command(self, command: str):
        """
        处理输入的命令
        Args:
            command: 命令字符串
        """
        command = command.strip()
        
        if not command.startswith("/"):
            return
        
        parts = command.split()
        cmd = parts[0].lower()
        
        if cmd == "/help" or cmd == "/h":
            self._show_help()
        
        elif cmd == "/list" or cmd == "/l":
            self._list_models()
        
        elif cmd == "/switch" or cmd == "/s":
            if len(parts) < 2:
                self.output_manager.print_message("\n[命令] 使用方法: /switch <模型名称>")
                self.output_manager.print_message("[命令] 示例: /switch chinese")
            else:
                model_name = parts[1].lower()
                self._switch_model(model_name)
        
        elif cmd == "/current" or cmd == "/c":
            self._show_current_model()
        
        elif cmd == "/quit" or cmd == "/q" or cmd == "/exit":
            self.output_manager.print_message("\n[命令] 正在退出程序...")
            self._is_listening = False
            if self._app_ref:
                self._app_ref._is_running = False
        
        else:
            self.output_manager.print_message(f"\n[命令] 未知命令: {cmd}")
            self.output_manager.print_message("[命令] 输入 /help 查看帮助")
    
    def _show_help(self):
        """显示帮助信息"""
        self.output_manager.print_message("\n" + "="*60)
        self.output_manager.print_message("FunASR 模型热切换控制台程序 - 帮助信息")
        self.output_manager.print_message("="*60)
        self.output_manager.print_message("\n命令输入方式:")
        self.output_manager.print_message("  按 '/' 键进入命令模式")
        self.output_manager.print_message("  输入命令后按回车执行")
        self.output_manager.print_message("  按 ESC 键取消命令输入")
        self.output_manager.print_message("\n可用命令:")
        self.output_manager.print_message("  /help, /h      - 显示此帮助信息")
        self.output_manager.print_message("  /list, /l      - 列出所有可用的预设模型")
        self.output_manager.print_message("  /switch, /s <模型名> - 切换到指定模型")
        self.output_manager.print_message("  /current, /c   - 显示当前使用的模型")
        self.output_manager.print_message("  /quit, /q      - 退出程序")
        self.output_manager.print_message("\n模型切换示例:")
        self.output_manager.print_message("  按 / 键，然后输入: switch chinese")
        self.output_manager.print_message("  按 / 键，然后输入: switch english")
        self.output_manager.print_message("  按 / 键，然后输入: switch funasr-nano")
        self.output_manager.print_message("\n" + "="*60)
    
    def _list_models(self):
        """列出所有预设模型"""
        models = self.model_manager.list_models()
        current_config = self.model_manager.get_current_config()
        
        self.output_manager.print_message("\n" + "="*60)
        self.output_manager.print_message("可用模型列表")
        self.output_manager.print_message("="*60)
        self.output_manager.print_message(f"\n{'模型名称':<20} {'语言':<10} {'描述'}")
        self.output_manager.print_message("-"*60)
        
        for name, config in models.items():
            marker = "*" if current_config and current_config.name == name else " "
            self.output_manager.print_message(f"{marker}{name:<19} {config.language:<10} {config.description}")
        
        self.output_manager.print_message("-"*60)
        self.output_manager.print_message("* 表示当前正在使用的模型")
        self.output_manager.print_message("="*60)
    
    def _switch_model(self, model_name: str):
        """
        切换模型
        Args:
            model_name: 模型名称
        """
        config = self.model_manager.get_model_info(model_name)
        
        if config is None:
            self.output_manager.print_message(f"\n[命令] 错误: 未找到模型 '{model_name}'")
            self.output_manager.print_message("[命令] 输入 /list 查看可用模型")
            return
        
        current_config = self.model_manager.get_current_config()
        if current_config and current_config.name == model_name:
            self.output_manager.print_message(f"\n[命令] 已经在使用模型: {model_name}")
            return
        
        self.output_manager.print_message(f"\n[命令] 准备切换到模型: {model_name}")
        self.output_manager.print_message(f"[命令] 模型描述: {config.description}")
        
        self.output_manager.print_message("\n[命令] 注意: 模型切换过程中，语音识别会短暂暂停")
        self.output_manager.print_message("[命令] 正在切换模型，请稍候...\n")
        
        success = self.model_manager.switch_model(model_name)
        
        if success:
            self.asr_processor.reset()
            self.output_manager.print_message(f"\n[命令] 模型切换成功! 当前模型: {model_name}")
        else:
            self.output_manager.print_message(f"\n[命令] 模型切换失败!")
    
    def _show_current_model(self):
        """显示当前模型信息"""
        config = self.model_manager.get_current_config()
        
        self.output_manager.print_message("\n" + "="*60)
        self.output_manager.print_message("当前模型信息")
        self.output_manager.print_message("="*60)
        
        if config:
            self.output_manager.print_message(f"\n模型名称: {config.name}")
            self.output_manager.print_message(f"模型ID: {config.model_id}")
            self.output_manager.print_message(f"语言: {config.language}")
            self.output_manager.print_message(f"描述: {config.description}")
            self.output_manager.print_message(f"是否流式: {'是' if config.is_streaming else '否'}")
        else:
            self.output_manager.print_message("\n当前没有加载任何模型")
        
        self.output_manager.print_message("\n" + "="*60)


class FunASRHotSwitchApp:
    """FunASR模型热切换应用主类"""
    
    def __init__(self, default_model: str = "chinese"):
        """
        初始化应用
        Args:
            default_model: 默认加载的模型名称
        """
        self.default_model = default_model
        
        self.output_manager = OutputManager()
        self.model_manager = ModelManager(output_manager=self.output_manager)
        self.audio_recorder = AudioRecorder()
        self.asr_processor = ASRProcessor(
            model_manager=self.model_manager,
            output_manager=self.output_manager,
            result_callback=self._on_asr_result,
        )
        self.command_listener = CommandListener(
            model_manager=self.model_manager,
            asr_processor=self.asr_processor,
            audio_recorder=self.audio_recorder,
            output_manager=self.output_manager,
        )
        self.command_listener.set_app_ref(self)
        
        self._is_running = False
    
    def start(self) -> bool:
        """
        启动应用
        Returns:
            bool: 是否启动成功
        """
        self.output_manager.print_message("\n" + "="*60)
        self.output_manager.print_message("FunASR 模型热切换控制台程序")
        self.output_manager.print_message("="*60)
        self.output_manager.print_message("\n[系统] 正在初始化...")
        
        self.output_manager.print_message(f"\n[系统] 加载默认模型: {self.default_model}")
        if not self.model_manager.load_model(self.default_model):
            self.output_manager.print_message("[系统] 错误: 无法加载默认模型")
            return False
        
        self.output_manager.print_message("\n[系统] 启动音频录制器...")
        if not self.audio_recorder.start():
            self.output_manager.print_message("[系统] 错误: 无法启动音频录制器")
            return False
        
        self.output_manager.print_message("\n[系统] 启动ASR处理器...")
        self.asr_processor.start()
        
        self.output_manager.print_message("\n[系统] 启动命令监听器...")
        self.command_listener.start()
        
        self._is_running = True
        
        self._show_welcome_message()
        
        return True
    
    def run(self):
        """运行主循环"""
        if not self._is_running:
            if not self.start():
                return
        
        self.output_manager.print_message("\n[系统] 程序已启动，正在监听语音输入...")
        self.output_manager.print_message("[系统] 按 '/' 键输入命令，输入 /help 查看帮助\n")
        
        try:
            while self._is_running:
                audio_chunk = self.audio_recorder.get_audio_chunk(timeout=0.1)
                
                if audio_chunk is not None:
                    self.asr_processor.add_audio(audio_chunk)
                
                if not self.command_listener._is_listening:
                    break
                
                time.sleep(0.001)
                
        except KeyboardInterrupt:
            self.output_manager.print_message("\n\n[系统] 收到中断信号，正在退出...")
        finally:
            self.stop()
    
    def stop(self):
        """停止应用"""
        self.output_manager.print_message("\n[系统] 正在停止...")
        
        self._is_running = False
        
        self.command_listener.stop()
        self.asr_processor.stop()
        self.audio_recorder.stop()
        self.model_manager.unload_model()
        
        self.output_manager.print_message("\n[系统] 程序已退出")
    
    def _on_asr_result(self, text: str, is_final: bool):
        """
        ASR结果回调
        Args:
            text: 识别文本
            is_final: 是否为最终结果
        """
        if is_final:
            self.output_manager.print_message(f"[最终] {text}")
        else:
            self.output_manager.print_partial(f"[中间] {text}")
    
    def _show_welcome_message(self):
        """显示欢迎信息"""
        self.output_manager.print_message("\n" + "="*60)
        self.output_manager.print_message("欢迎使用 FunASR 模型热切换控制台程序!")
        self.output_manager.print_message("="*60)
        self.output_manager.print_message("\n功能说明:")
        self.output_manager.print_message("  - 实时麦克风语音识别")
        self.output_manager.print_message("  - 支持模型热切换（无需重启程序）")
        self.output_manager.print_message("  - 多语言模型支持")
        self.output_manager.print_message("  - 稳定的命令输入环境")
        self.output_manager.print_message("\n使用方法:")
        self.output_manager.print_message("  1. 对着麦克风说话，程序会实时显示识别结果")
        self.output_manager.print_message("  2. 按 '/' 键进入命令模式，输入命令进行模型切换等操作")
        self.output_manager.print_message("  3. 按 ESC 键取消命令输入")
        self.output_manager.print_message("\n可用命令:")
        self.output_manager.print_message("  按 / 键后输入: help    - 显示帮助信息")
        self.output_manager.print_message("  按 / 键后输入: list    - 列出所有可用模型")
        self.output_manager.print_message("  按 / 键后输入: switch <模型名> - 切换到指定模型")
        self.output_manager.print_message("  按 / 键后输入: current - 显示当前模型")
        self.output_manager.print_message("  按 / 键后输入: quit    - 退出程序")
        self.output_manager.print_message("\n" + "="*60)
        self.output_manager.print_message("程序已就绪，开始说话吧!")
        self.output_manager.print_message("提示: 按 '/' 键输入命令")
        self.output_manager.print_message("="*60 + "\n")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="FunASR 模型热切换控制台程序",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python funasr_hot_switch.py
  python funasr_hot_switch.py --model english
  python funasr_hot_switch.py --model funasr-nano
        """
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="chinese",
        help="默认加载的模型名称 (默认: chinese)",
        choices=[
            "chinese", "chinese-large", "english", 
            "japanese", "korean", "cantonese",
            "funasr-nano", "sensevoice"
        ]
    )
    
    parser.add_argument(
        "--list-models", "-l",
        action="store_true",
        help="列出所有可用的模型"
    )
    
    args = parser.parse_args()
    
    if args.list_models:
        print("\n可用模型列表:")
        print("  chinese       - 中文流式识别模型 (Paraformer，支持中英文)")
        print("  chinese-large - 中文大模型流式识别 (Paraformer-large，支持中英文)")
        print("  english       - 英文流式识别模型 (UniASR)")
        print("  japanese      - 日语流式识别模型 (UniASR)")
        print("  korean        - 韩语流式识别模型 (UniASR)")
        print("  cantonese     - 粤语流式识别模型 (UniASR，简体中文输出)")
        print("  funasr-nano   - Fun-ASR-Nano 多语言模型 (支持31种语言)")
        print("  sensevoice    - SenseVoice 多语言语音识别模型 (支持中、英、日、韩、粤)")
        print("")
        return
    
    app = FunASRHotSwitchApp(default_model=args.model)
    
    try:
        app.run()
    except Exception as e:
        print(f"\n[系统] 程序运行错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if app._is_running:
            app.stop()


if __name__ == "__main__":
    main()
