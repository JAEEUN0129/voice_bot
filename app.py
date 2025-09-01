from pathlib import Path
from dotenv import load_dotenv
import os, re, io

# .env 로드
load_dotenv(dotenv_path=Path(__file__).parent / ".env")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

import streamlit as st
from openai import OpenAI

# 마이크 녹음 모듈 (없어도 앱이 죽지 않게 가드)
try:
    from audio_recorder_streamlit import audio_recorder
    HAS_AUDIO_REC = True
except Exception:
    HAS_AUDIO_REC = False

client = OpenAI()

# ===== 감정 스코어/설정 =====
POS_WORDS = ["고마워", "좋아", "행복", "설레", "편해", "힘이 나", "기대", "보고 싶", "함께", "좋은 시간", "사랑", "고맙", "든든"]
NEG_WORDS = ["미안", "힘들", "불안", "걱정", "외롭", "화났", "짜증", "싫어", "지쳤", "우울"]

def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()

def mood_delta(text: str) -> int:
    t = _norm(text)
    pos = sum(_norm(w) in t for w in POS_WORDS)
    neg = sum(_norm(w) in t for w in NEG_WORDS)
    return (1 if pos > 0 else 0) - (1 if neg > 0 else 0)

# ===== 공통 렌더러 =====
def render_history(history):
    for m in history:
        if m["role"] == "user":
            with st.chat_message("user"):
                st.markdown(m["content"])   # 사용자 오디오는 보여주지 않음
        else:
            with st.chat_message("assistant"):
                label = "상담사 🥸" if m.get("speaker") == "coach" else "남자친구🩷"
                st.markdown(f"{label} : {m['content']}")
                if m.get("audio"):          # 봇의 TTS만 재생
                    st.audio(m["audio"], format=m.get("audio_format", "audio/mp3"))

# ===== OpenAI 래퍼 =====
def chat_complete(model, system, history, temp=0.7):
    messages = [{"role":"system","content":system}] + history
    r = client.chat.completions.create(model=model, messages=messages, temperature=temp, max_tokens=600)
    return r.choices[0].message.content

def tts_bytes(text: str, voice: str="verse") -> bytes:
    r = client.audio.speech.create(model="gpt-4o-mini-tts", voice=voice, input=text)
    return getattr(r, "content", r)

def stt_text(wav_bytes: bytes) -> str:
    bio = io.BytesIO(wav_bytes); bio.name = "input.wav"
    r = client.audio.transcriptions.create(model="whisper-1", file=bio)
    return r.text

# ===== 상담 → 시뮬레이션 맥락요약(핵심만 1~2문장) =====
def build_sim_context(chat_hist: list) -> str:
    recent = [m for m in chat_hist if (m["role"]=="user") or (m.get("speaker")=="coach")]
    recent = recent[-20:]
    if not recent:
        return ""
    hist_for_api = [{"role":m["role"], "content":m["content"]} for m in recent]
    sys = (
        "너는 요약가다. 사용자와 상담사의 대화를 1~2문장으로 요약해라. "
        "특히 '싸웠다/갈등/다툼' 관련 사실, 원인/감정/요구사항을 포함해라. 불필요한 수사는 빼라."
    )
    try:
        summary = chat_complete("gpt-4o-mini", sys, hist_for_api, temp=0.2)
    except Exception:
        summary = ""
    return summary.strip()

# ===== 시뮬레이션 시작 트리거(폭 넓게) =====
SIM_START_WORDS = ["y","yes","네","응","어","엉","웅","ㅇㅇ","시작","ㄱㄱ","고고","start","go"]
def wants_sim_start(txt: str) -> bool:
    t = _norm(txt)
    if "시뮬" in t:
        return True
    # 단답(어/엉/웅 등)이나 포함형(시작하자 등) 모두 허용
    return any(t == _norm(w) or _norm(w) in t for w in SIM_START_WORDS)

# ===== 종료 키워드 =====
END_KWS = ["끝", "종료", "그만", "여기까지", "마무리", "stop", "end"]
def wants_end(txt: str) -> bool:
    t = txt.strip().lower()
    return any(k in t for k in END_KWS)

# ===== 메인 =====
def run_app():
    st.markdown("## 연애 상담사🥸 & 남자친구🩷 시뮬레이션\n먼저 상담사에게 고민을 털어놓으세요!")

    if not OPENAI_API_KEY:
        st.error("OPENAI_API_KEY가 설정되지 않았습니다(.env 확인)."); return

    ss = st.session_state
    if "chat_history" not in ss:
        ss.chat_history = []   # {role:"user"/"assistant", content:str, speaker:"coach"/"boyfriend", audio:bytes?}
    if "mode" not in ss:
        ss.mode = "coach"      # 상담부터 시작
    if "affinity_pct" not in ss:
        ss.affinity_pct = 0    # 공략률(%)
    if "sim_context" not in ss:
        ss.sim_context = ""    # 상담 내용 요약(시뮬 반영용)

    # 사이드바: 모드/요약 갱신
    st.sidebar.subheader("설정")
    ss.mode = "boyfriend" if st.sidebar.toggle("남자친구 시뮬레이션으로 전환", value=(ss.mode=="boyfriend")) else "coach"
    if st.sidebar.button("상담 내용을 시뮬 반영(요약 갱신)"):
        ss.sim_context = build_sim_context(ss.chat_history)
        st.sidebar.success("요약 갱신 완료")

    # 과거 대화 렌더링
    render_history(ss.chat_history)

    # ===== 상담사 모드(텍스트) =====
    if ss.mode == "coach":
        user_text = st.chat_input("상담사에게 메시지 입력")
        if not user_text:
            return

        ss.chat_history.append({"role":"user","content":user_text})
        with st.chat_message("user"):
            st.markdown(user_text)

        sys = (
            "당신은 최고의 연애 상담사 챗봇입니다.\n"
            "다음은 답변 순서입니다.\n\n"
            "1) 상황 분석\n"
            "2) 남자친구 심리 분석\n"
            "3) 구체적 공략 전략(행동/메시지 예시)\n"
            "4) 한줄 요약(공략을 간략히 한 줄로 마무리).\n\n"
            "### 지시사항 ###\n"
            "1. 사용자가 남자친구와의 상황을 설명하면 순서대로 한 질문당 한 답변 씩 응답하세요.\n"
            "2. 메타 멘트(역할 설명/전환 공지)는 절대 쓰지 마세요.\n"
            "3. 한줄 요약까지 끝나면 마지막에는 항상 \"직접 시뮬레이션 해볼래요?\"라고 물으세요."
        )
        hist_api = [{"role":m["role"],"content":m["content"]} for m in ss.chat_history]

        with st.chat_message("assistant"):
            ph = st.empty()
            with st.spinner("상담사가 생각 중..."):
                bot = chat_complete("gpt-4o-mini", sys, hist_api, temp=0.7)
            ph.markdown(f"상담사 🥸 : {bot}")

        ss.chat_history.append({"role":"assistant","content":bot,"speaker":"coach"})

        # 상담사가 제안한 뒤 사용자가 어/엉/웅/응/ㅇㅇ/시작 등으로 답하면 즉시 시뮬 모드로
        if wants_sim_start(user_text):
            ss.sim_context = build_sim_context(ss.chat_history)
            ss.mode = "boyfriend"

    # ===== 남자친구 모드(음성) =====
    else:
        st.info("🎙️ 아래 버튼을 눌러 말하세요. 녹음이 끝나면 자동 전송됩니다.")

        # (1) 평가 버튼을 먼저 처리 → 이 프레임에서는 마이크를 렌더링하지 않음
        if st.button("대화 마무리(평가)", key="eval_btn"):
            pct = ss.affinity_pct
            if pct >= 50:
                with st.chat_message("assistant"):
                    st.success(f"공략 성공!❣️❣️❣️ : {pct:.0f}%")
                st.balloons()
            else:
                with st.chat_message("assistant"):
                    st.error(f"공략 실패! 재도전하세요💢💔 : {pct:.0f}%")
            # 초기화 후 마이크 렌더링 방지
            ss.affinity_pct = 0
            ss.sim_context = ""
            st.stop()

        # (2) 마이크 렌더링
        if not HAS_AUDIO_REC:
            st.warning("녹음 모듈이 없어 텍스트 입력으로 대체합니다. pip install audio-recorder-streamlit")
            audio_bytes = None
            user_spoken = st.chat_input("남자친구에게 말하기")
        else:
            audio_bytes = audio_recorder(text="눌러서 말하기", icon_size="2x", key="mic_button")
            user_spoken = None

        # 입력 대기
        if not audio_bytes and not user_spoken:
            return

        # 1) STT (또는 텍스트 바로 사용)
        if audio_bytes:
            with st.spinner("음성 인식 중..."):
                try:
                    user_text = stt_text(audio_bytes)
                except Exception as e:
                    st.error(f"STT 오류: {e}"); return
        else:
            user_text = user_spoken

        # 종료 키워드 처리
        end_flag = wants_end(user_text)

        # 2) 내 메시지(텍스트만 누적 표시 — 사용자 오디오는 숨김)
        ss.chat_history.append({"role":"user","content":user_text})
        with st.chat_message("user"):
            st.markdown(user_text)

        # 3) 상담 요약 + 주어 역전 방지 규칙
        context_str = ss.sim_context.strip()
        context_block = f"\n[대화 맥락 요약]\n{context_str}\n" if context_str else ""
        sys = (
            "너는 사용자의 남자친구다. 1인칭 '나/너'로만 말해라. "
            "여자친구와의 문제가 있으니 처음엔 쌀쌀맞게, 하지만 감정이 풀리면 따뜻하고 편안한 톤으로 말해. \n"
            "1~3문장, 필요하면 짧은 질문 1개. 메타 멘트/라벨은 쓰지 마라."
            + context_block +
            ("맥락 요약이 있으면 반드시 그 내용을 반영해 대답하라. " if context_str else "") +
            "\n[시점/주어 매핑 규칙]\n"
            "- 대화 입력자는 '상대(=너)'다. 상대가 말하는 '나/내/내가'는 항상 상대 자신.\n"
            "- 상대가 '내가 네 생일을 잊었어'라고 말하면 의미는 '상대가 남자친구의 생일을 잊었다'.\n"
            "- 절대 너(남자친구)가 사용자의 잘못을 자신의 잘못으로 바꿔 말하지 마라.\n"
            "\n[상대의 방금 발화 원문]\n" + user_text + "\n"
            "위 규칙을 따라 올바른 시점으로 해석해 답하라."
        )
        hist_api = [{"role":m["role"],"content":m["content"]} for m in ss.chat_history]

        # 4) 답변 생성
        with st.chat_message("assistant"):
            ph = st.empty()
            with st.spinner("남자친구가 답장 중..."):
                try:
                    bot = chat_complete("gpt-4o-mini", sys, hist_api, temp=0.9)
                except Exception as e:
                    ph.error(f"API 오류: {e}"); return
            ph.markdown(f"남자친구🩷 : {bot}")

        # 5) 공략률 업데이트(누적 %)
        md = mood_delta(bot)  # -1 / 0 / +1
        # +1: +22%, 0: +8%, -1: -18% → 2~4턴에 50% 넘기기 쉬움
        delta_pct = 22 if md > 0 else (8 if md == 0 else -18)
        ss.affinity_pct = max(0, min(100, ss.affinity_pct + delta_pct))

        # 6) TTS (남자 목소리)
        bot_msg = {"role":"assistant","content":bot,"speaker":"boyfriend"}
        try:
            with st.spinner("음성 합성 중..."):
                mp3 = tts_bytes(bot, voice="verse")
            bot_msg.update({"audio": mp3, "audio_format": "audio/mp3"})
        except Exception:
            mp3 = None
        ss.chat_history.append(bot_msg)
        if mp3:
            st.audio(mp3, format="audio/mp3")

        # 7) 종료 키워드로 평가
        if end_flag:
            pct = ss.affinity_pct
            if pct >= 50:
                with st.chat_message("assistant"):
                    st.success(f"공략 성공!❣️❣️❣️ : {pct:.0f}%")
                st.balloons()
            else:
                with st.chat_message("assistant"):
                    st.error(f"공략 실패! 재도전하세요💢💔 : {pct:.0f}%")
            ss.affinity_pct = 0
            ss.sim_context = ""

if __name__ == "__main__":
    run_app()
