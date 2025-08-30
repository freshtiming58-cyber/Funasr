import os
import sys
import soundfile as sf

from modelscope.pipelines import pipeline
# ———— 环境变量 & 模型目录 ————
os.environ['MODELSCOPE_CACHE'] = r"D:/vandProject/AliASR/AiModel"
# os.environ['MODELSCOPE_NO_DOWNLOAD'] = '1'

if getattr(sys, 'frozen', False):
    BASE_DIR = sys._MEIPASS # 打包为 exe 时，临时解压目录
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))# 开发环境下当前文件所在路径
spk_dir = os.path.join(BASE_DIR, "AiModel", "models", "iic", "speech_campplus_sv_zh-cn_16k-common")

sv_pipeline = pipeline(
    task='speaker-verification',
    model=spk_dir,
    model_revision='v1.0.0',
    # offline=True,
    # local_files_only=True,
    # disable_update=True
)

# 用于存储每个 IP 独立的 speaker_db
speaker_map = {}  # { ip: { speaker_id: data, ... } }
SAVE_DIR = "SpkData"
os.makedirs(SAVE_DIR, exist_ok=True)  # 确保目录存在

def add_new_speaker(ip, audio_array):
    if ip not in speaker_map:
        speaker_map[ip] = {}
    speaker_id = len(speaker_map[ip]) + 1
    name = f"说话人{speaker_id}"
    speaker_map[ip][speaker_id] = {
        "name": name,
        "audios": [audio_array]
    }
    return speaker_id, name


first_load = True

def is_same_speaker(ip, audio_array):
    global first_load
    if first_load:
        load_ip_speakers(ip)
        first_load = False

    if ip not in speaker_map or not speaker_map[ip]:
        # 没有记录，直接新增
        return add_new_speaker(ip, audio_array)
    """判断audio_array是否属于已有说话人，返回 (True, speaker_id) 或 (False, None)"""
    best_spk_id = None
    best_score = float('-1')  # 初始化为负1，保证任何得分都会比它大
    threshold = 0.62  # 相似度阈值，自己调整
    score = -1 # 每段音频的匹配分数
    max_speaker = 5  # 最多保存的说话人数
    for spk_id, spk_data in speaker_map[ip].items():
        # 取该说话人音频和传入音频做比对
        audios = spk_data.get("audios", [])
        for ref_audio in audios:
            result = sv_pipeline([ref_audio, audio_array])
            score = result['score']
            if score > best_score:
                best_score = score
                best_spk_id = spk_id
        print(f"比对说话人ID {spk_id} 得分: {score}")

        if score > best_score:
            best_score = score
            best_spk_id = spk_id
        #遍历后有了最好成绩
    if best_score >= threshold:
        # 保存该音频
        save_speaker_audio(ip, best_spk_id, audio_array)
        name = speaker_map[ip][best_spk_id]["name"]
        return best_spk_id, name
    else:
        # 没有匹配到说话人
        if len(speaker_map[ip]) < max_speaker:#如果小于5人则添加
            new_spk_id, name = add_new_speaker(ip, audio_array)
            return new_spk_id, name
        return None, None
    # 如果循环结束还没找到，就新增说话人


def save_speaker_samples(ip):
    if ip not in speaker_map:
        return

    ip_dir = os.path.join(SAVE_DIR, ip)
    os.makedirs(ip_dir, exist_ok=True)

    for spk_id, spk_data in speaker_map[ip].items():
        audios = spk_data.get("audios", [])
        name = spk_data.get("name", f"说话人{spk_id}")

        for idx, audio_array in enumerate(audios, start=1):
            filename = f"{name}_样本_{spk_id}-{idx}.wav"
            file_path = os.path.join(ip_dir, filename)

            # 删除同 spk_id 的旧文件（无论原来的名字是什么）
            for f in os.listdir(ip_dir):
                if f.endswith(f"_{spk_id}-{idx}.wav") and f != filename:
                    os.remove(os.path.join(ip_dir, f))

            sf.write(file_path, audio_array, samplerate=16000)
            print(f"✅ 保存音频: {file_path}")



MAX_HISTORY = 1        # 最多保存 3 条
MIN_DURATION = 2.0     # 每条至少 5 秒（单位：秒）


def save_speaker_audio(ip, spk_id, audio_array):
    """保存每个说话人最新一段音频"""
    if ip not in speaker_map:
        speaker_map[ip] = {}
    # 保存字典结构
    if spk_id not in speaker_map[ip]:
        speaker_map[ip][spk_id] = {"audios": []}

    spk_data = speaker_map[ip][spk_id]
    new_duration = get_audio_duration(audio_array)

    if new_duration < MIN_DURATION:
        print(f"说话人 {spk_id} 新音频不足 {MIN_DURATION}s 不采用")
        return

    # 保留最新一段
    spk_data["audios"] = [audio_array]
    print(f"✅ 说话人 {spk_id} 最新音频已保存")



def get_audio_duration(audio, sample_rate=16000):
    """获取音频时长（秒），支持文件路径或numpy数组"""
    import numpy as np
    import soundfile as sf

    if isinstance(audio, str):  # 文件路径
        data, sr = sf.read(audio)
        return len(data) / sr
    elif isinstance(audio, np.ndarray):  # 内存数组
        return len(audio) / float(sample_rate)
    else:
        raise TypeError("Unsupported audio type for get_audio_duration")


def load_ip_speakers(ip):
    """加载指定 IP 的所有历史样本到 speaker_map"""
    ip_path = os.path.join(SAVE_DIR, ip)
    if not os.path.exists(ip_path) or not os.path.isdir(ip_path):
        print(f"IP {ip} 没有历史样本")
        return

    if ip not in speaker_map:
        speaker_map[ip] = {}

    for filename in os.listdir(ip_path):
        if not filename.endswith(".wav"):
            continue
        # 文件名: '说话人3_样本_3-1.wav'
        name_part = filename.split("_样本_")[0]  # 'Alice'
        spk_id = int(filename.split("_样本_")[1].split("-")[0])  # '3'

        wav_path = os.path.join(ip_path, filename)
        audio, sr = sf.read(wav_path)

        if spk_id not in speaker_map[ip]:
            speaker_map[ip][spk_id] = {
                "name": name_part,
                "audios": []
            }
        speaker_map[ip][spk_id]["audios"].append(audio)

    print(f"已加载 IP {ip} 的说话人样本: {[speaker_map[ip][k]['name'] for k in speaker_map[ip]]}")


def update_speakers(ip, speakers):
    """
    更新指定 IP 下的所有说话人。
    - 只保留传入的 speakers，其余 spk 会被删除
    - 如果 spk 已存在则更新 name
    - 如果 spk 不存在则新建，audios 为空
    """
    if ip not in speaker_map:
        speaker_map[ip] = {}

    # 收集本次传入的 spk
    new_spks = set()

    for speaker in speakers:
        spk = speaker["spk"]
        name = speaker["name"]
        new_spks.add(spk)

        spk_data = speaker_map[ip].get(spk)
        if spk_data is None:
            speaker_map[ip][spk] = {"name": name, "audios": []}
        else:
            if isinstance(spk_data, dict):
                spk_data["name"] = name
            else:
                # 兼容旧结构
                speaker_map[ip][spk] = {"name": name, "audios": spk_data}

    # 删除未在本次传入的 spk
    to_delete = [spk for spk in speaker_map[ip] if spk not in new_spks]
    for spk in to_delete:
        del speaker_map[ip][spk]

    print(f"✅ 已更新说话人 (IP={ip}): {[s['name'] for s in speakers]}")

