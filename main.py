import json
import asyncio

import uvicorn
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime, timedelta
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from asr import process_audio
from spk import is_same_speaker, save_speaker_samples, update_speakers

app = FastAPI(title="FunASR 服务", description="ASR+PUNC 离线识别服务", version="1.0")

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ———— 全局状态管理 ————
session_buffers = defaultdict(list)  # 存储各会话的音频片段
session_last_active = {}  # 记录会话最后活动时间
session_cleanup_interval = 30  # 清理任务间隔(秒)
session_timeout = 300  # 会话超时时间(秒)

# ———— 定时清理过期会话 ————
async def cleanup_expired_sessions():
    while True:
        now = datetime.now()
        expired_sessions = [
            session_id for session_id, last_active in session_last_active.items()
            if (now - last_active).total_seconds() > session_timeout
        ]

        for session_id in expired_sessions:
            if session_id in session_buffers:
                del session_buffers[session_id]
            if session_id in session_last_active:
                del session_last_active[session_id]
            print(f"🧹 清理过期会话: {session_id}")

        await asyncio.sleep(session_cleanup_interval)


# ———— 应用生命周期事件 ————
@app.on_event("startup")
async def startup_event():
    asyncio.create_task(cleanup_expired_sessions())
    print("✅ 服务启动，会话清理任务已开启")


# ———— WebSocket 端点 ————
allowed_websocket_origins = ["http://localhost",
                             "http://127.0.0.1", "http://localhost:8088"]

MAX_CONNECTIONS = 5  # 最大同时客户端数
connection_semaphore = asyncio.Semaphore(MAX_CONNECTIONS)
# 存储每个客户端的 SPK 线程池
client_spk_executors = {}

#服务接收主方法
@app.websocket("/ws/asr")
async def websocket_endpoint(websocket: WebSocket):
    ip = None
    # 尝试获取连接许可
    try:
        await connection_semaphore.acquire()
        await websocket.accept()
        print(f"✅ WebSocket 客户端已连接: {websocket.client.host}")
        ip = websocket.client.host
        # 为这个客户端创建独立 SPK 线程池，最多 1 个线程
        spk_executor = ThreadPoolExecutor(max_workers=1)
        client_spk_executors[ip] = spk_executor

        silence_chunks = 0
        silence_chunk_limit = 1
        rms_threshold = 0.01
        recording_started = False  # 是否开始录音
        sentence_buffer = []  # 一句话的音频
        while True:
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                print("🔌 客户端主动断开 (WebSocketDisconnect)", flush=True)
                break  # 跳出循环

            if message["type"] == "websocket.disconnect":
                print("🔌 客户端主动断开", flush=True)
                break

            if "text" in message and message["text"]:
                # 解析文本消息
                try:
                    msg_json = json.loads(message["text"])
                    if msg_json.get("type") == "speakers":
                        update_speakers(ip, msg_json["list"])
                        # print(f"✅ 已注册所有说话人: {[s['name'] for s in msg_json['list']]}")
                        continue

                    if msg_json.get("type") == "__END__":
                        print("收到前端结束标记，立即处理当前音频")
                        if sentence_buffer:
                            await handle_audio_result(ip, sentence_buffer, websocket)
                        else:
                            print("⚠️ 缓冲区为空，无需处理")
                        break  # 主动关闭连接
                except json.JSONDecodeError:
                    # 普通字符串消息，比如 "__END__"
                    if message["text"] == "__END__":
                        print("旧版字符串信息，需尽快改为json格式")
                        if sentence_buffer:
                            await handle_audio_result(ip, sentence_buffer, websocket)
                        else:
                            print("⚠️ 缓冲区为空，无需处理")
                        break  # 主动关闭连接
                    else:
                        print(f"⚠️ 未知文本消息: {message['text']}")
                continue

            data = message.get("bytes")
            if data is None:
                print("⚠️ 非二进制数据或空包，忽略")
                continue

            audio_block = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            rms = np.sqrt(np.mean(audio_block ** 2))
            # print(f"录音块长度: {len(audio_block)}, RMS强度: {rms:.5f}", flush=True)
            # 初始状态为true
            if not recording_started:
                # 录音未开始时，先看音量是否达标
                if rms < rms_threshold:
                    # print("音量过小，丢弃")
                    continue
                else:
                    print("检测到有效音量，开始录音")
                    recording_started = True
                    sentence_buffer.append(audio_block)
                    silence_chunks = 0

            else:
                # 已开始录音，直接收集
                sentence_buffer.append(audio_block)

            # 静音检测
            if rms < rms_threshold:
                silence_chunks += 1
            else:
                silence_chunks = 0

            if silence_chunks >= silence_chunk_limit :
                #执行语言识别逻辑，并清空录入音频队列
                sentence_buffer, silence_chunks, recording_started = await handle_audio_result(ip,sentence_buffer,
                                                                                               websocket)
                # sentence_buffer.clear()
                # # 重置状态，准备下一句话
                # silence_chunks = 0
                # recording_started = False
    except Exception as e:
        print(f"❌ WebSocket异常: {str(e)}")
    finally:
        print("🔌 客户端连接已断开")
        save_speaker_samples(ip)
        try:
            await websocket.close() # 安全关闭 WebSocket
        except RuntimeError:
            pass  # 已经关闭，忽略
            # 关闭客户端 SPK 线程池
        spk_executor = client_spk_executors.pop(ip, None)
        if spk_executor is not None:
            spk_executor.shutdown(wait=False)
        # 释放信号量，保证其他客户端可以接入
        connection_semaphore.release()
        print(f"🔌 连接许可已释放: {websocket.client.host}")

executor_asr = ThreadPoolExecutor(max_workers=5)
import uuid

async def handle_audio_result(ip, sentence_buffer, websocket):
    full_audio = np.concatenate(sentence_buffer)

    # 生成本次识别的唯一 ID
    request_id = str(uuid.uuid4())

    # 先做 ASR（异步放进进程池）
    loop = asyncio.get_running_loop()
    text = await loop.run_in_executor(executor_asr, process_audio, full_audio)

    if text:
        await websocket.send_text(json.dumps({
            "type": "result_asr",
            "id": request_id,  # 给前端一个 ID
            "text": text
        }, ensure_ascii=False))

        # 后台启动 SPK（进程池）
        _ = asyncio.create_task(process_spk_async(ip, full_audio, websocket, request_id))
    else:
        await websocket.send_text(json.dumps({
            "type": "tip",
            "text": "asr未识别出人声"
        }, ensure_ascii=False))

    return [], 0, False

async def process_spk_async(ip, audio_data, websocket, request_id):
    loop = asyncio.get_running_loop()
    executor_spk = client_spk_executors[ip]  # 获取该客户端的线程池
    spk, name = await loop.run_in_executor(executor_spk, is_same_speaker, ip, audio_data)
    try:
        await websocket.send_text(json.dumps({
            "type": "result_spk",
            "id": request_id,
            "spk": spk,
            "name":name
        }, ensure_ascii=False))
    except RuntimeError:
        print(f"⚠️ WebSocket 已关闭，无法发送 SPK 结果 {request_id}")



if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=5001,
        # 生产环境建议添加SSL
        # ssl_keyfile="key.pem",
        # ssl_certfile="cert.pem"
    )