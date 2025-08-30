import os
import sys
import traceback
from funasr import AutoModel
# ———— 环境变量 & 模型目录 ————
os.environ['MODELSCOPE_CACHE'] = r"D:/vandProject/AliASR/AiModel"
# os.environ['MODELSCOPE_NO_DOWNLOAD'] = '1'

if getattr(sys, 'frozen', False):
    BASE_DIR = sys._MEIPASS # 打包为 exe 时，临时解压目录
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))# 开发环境下当前文件所在路径
#使用相对路径获取模型位置
asr_dir = os.path.join(BASE_DIR, "AiModel","models", "iic",
                       "speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch")
punc_dir = os.path.join(BASE_DIR, "AiModel", "models", "iic", "punc_ct-transformer_zh-cn-common-vocab272727-pytorch")
# ———— 加载模型 ————
asr_model = AutoModel(
    model=asr_dir,
    # spk_model="damo/speech_campplus_sv_zh-cn_16k-common",
    offline=True,
    local_files_only=True,
    disable_update=True,
)

punc_model = AutoModel(
    model=punc_dir,
    offline=True,
    local_files_only=True,
    disable_update=True
)

#asr处理主方法
def process_audio(full_audio):
    try:
        # 1. ASR 识别（无标点）
        asr_result = asr_model.generate(input=full_audio)
        text_no_punc = extract_text(asr_result)

        if not text_no_punc:
            print(" ASR未识别到人声")
            return ""  # 返回空字符串

        # 2. 加标点
        punc_result = punc_model.generate(input=text_no_punc)
        text_with_punc = extract_text(punc_result)

        # 3. 取最终结果
        text_final = text_with_punc
        print(f" 识别结果: {text_final}")

        return text_final  #  返回结果

    except Exception as e:
        print(f"❌ 识别错误: {str(e)}")
        traceback.print_exc()

def extract_text(result):
    if isinstance(result, list) and result:
        return result[0].get("text", "").strip()
    elif isinstance(result, dict):
        return result.get("text", "").strip()
    return ""