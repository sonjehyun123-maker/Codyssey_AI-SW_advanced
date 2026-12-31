"""Lexicon Sentiment Analyzer with Negation/Intensifier Rules"""
import re
from collections import namedtuple

from konlpy.tag import Okt

# 점수: 3 = 매우 강함, 2 = 뚜렷함, 1 = 약함. 단어는 Okt의 기본형으로 적는다.
GENERAL_LEXICON = {
    3: """최고 최고다 완벽하다 완벽 훌륭하다 환상 환상적 감탄 대박 강추 사랑하다 굉장하다 끝내주다 경이롭다
          황홀하다 탁월하다 극찬""",
    2: """좋다 멋지다 멋있다 재미있다 재밌다 즐겁다 행복하다 행복 아름답다 예쁘다 만족 만족하다 만족스럽다 추천
          추천하다 감동 감동하다 감사하다 고맙다 유쾌하다 신나다 뛰어나다 친절하다 사랑스럽다 귀엽다 흥미롭다
          따뜻하다 웃기다 기쁘다 상쾌하다 good 통쾌하다 시원하다 맛있다 편하다 편리하다 사랑 매력 매력적 칭찬 굿 짱
          즐기다 재치 멋 유익하다 알차다 우수하다 완성도 대단하다 놀랍다 반하다 최상""",
    1: """괜찮다 깔끔하다 신선하다 새롭다 독특하다 색다르다 편안하다 밝다 기대 희망 자연스럽다 충분하다
          튼튼하다 빠르다 저렴하다 재미 흥미 볼거리 센스 인상 인상적 장점 훈훈하다 순수하다 유머 이쁘다
          건강하다 안전하다 성공 진심 웃음 공감 공감하다 응원 화이팅 정겹다""",
    -1: """아쉽다 부족하다 모자라다 어색하다 이상하다 평범하다 뻔하다 뻔 단순하다 어렵다 난해하다 애매하다 흔하다
           불편하다 복잡하다 답답하다 느리다 비싸다 약하다 싱겁다 무겁다 힘들다 그저 그닥 별로 별루 그다지 단점
           억지 억지로 과하다 의문 산만하다 허술하다 늘어지다 심심하다 안타깝다 바보 그만 밋밋하다 오버 굳이 괜히 졸리다 떨어지다""",
    -2: """나쁘다 싫다 재미없다 맛없다 지루하다 지루함 지루 실망 실망하다 실망스럽다 아깝다 유치하다 유치 짜증 화나다
           불쾌하다 불만 불친절하다 더럽다 거슬리다 어이없다 어이 허접하다 허접 엉망 엉성하다 부실하다 황당하다
           한심하다 지겹다 후회 후회하다 낭비 낭비하다 식상하다 어설프다 형편없다 답없다 노답 쓸데없다 시시하다
           끔찍하다 역겹다 심하다 망하다 망치다 속다 거짓말 싸구려 진부하다 조잡하다 구리다 욕 스트레스 헐다
           너무하다 포기 불량 고장 표절 이딴 bad""",
    -3: """최악 쓰레기 짜증나다 빡치다 혐오 혐오스럽다 사기 환불 토하다 거지 쓰레기다 최하 극혐""",
}

# 영화 리뷰에서만 뚜렷한 감정을 띠는 단어. A4-1의 Train 리뷰만 보고 골랐다.
DOMAIN_LEXICON = {
    3: "명작 걸작 수작 대작 꿀잼 레전드 띵작 인생영화",
    2: """여운 소름 소름끼치다 눈물 펑펑 울다 설레다 찡하다 짠하다 몰입 몰입도 빠져들다 잊다 생생하다 천재 탄탄하다
          잔잔하다 스릴 세련되다 간직 박수 본방 가슴 만점 존잼 돋다""",
    1: "꼭 다시 마지막 추억 교훈 감성 깊다 깊이 영상미 슬프다 아프다 무섭다 필요없다 넘치다 진리 생각나다 떠오르다 기억 마음",
    -1: "신파 뜬금 뜬금없다 차라리 질질 도대체 대체 도저히 대놓고 졸다 설정 개연 알바",
    -2: """발연기 막장 오글거리다 오그라들다 손발 병맛 장난 전형 삼류 허무하다 돈 수준 시간낭비 개연성 미화 식상 이하
           낚이다 낚시""",
    -3: "노잼 망작 졸작 쓰레기영화 핵노잼 개노잼 폭망",
}


def build_lexicon():
    """두 사전을 {단어: 점수}로 합친다. 같은 단어가 있으면 영화 사전이 우선한다."""
    lexicon = {}
    for table in (GENERAL_LEXICON, DOMAIN_LEXICON):
        for score, words in table.items():
            lexicon.update({word: score for word in words.split()})
    return lexicon


LEXICON = build_lexicon()

# 감성어 앞에 오는 부정어와 뒤에 오는 부정어. "별로"는 "별로 안 좋다"처럼 함께 쓰여서 뺐다.
PRE_NEGATIONS = {"안", "못"}
POST_NEGATIONS = {"않다", "없다", "아니다", "못하다"}
# 감성어와 뒤쪽 부정어 사이에 끼어도 건너뛰는 단어: "추천하고 싶지 않다", "지루할 틈이 없다"
LINK_WORDS = {"하다", "싶다", "되다", "틈", "새", "하나", "전혀"}

INTENSIFIERS = {
    "정말": 1.5, "정말로": 1.5, "진짜": 1.5, "너무": 1.5, "너무나": 1.5, "너무나도": 1.5, "참": 1.3,
    "매우": 2.0, "아주": 1.8, "무척": 1.8, "굉장히": 1.8, "엄청": 1.8, "완전": 1.8,
    "가장": 1.8, "제일": 1.8, "훨씬": 1.5, "더욱": 1.5, "존나": 2.0, "극도로": 2.5,
    "꽤": 1.2, "약간": 0.6, "조금": 0.7, "좀": 0.7, "살짝": 0.6, "다소": 0.7,
}
MAX_INTENSITY = 3.0       # 강조어가 여러 개 겹칠 때 배수의 상한
NEGATION_FACTOR = -0.8    # "좋지 않다"는 "나쁘다"보다 약하므로 뒤집으면서 조금 줄인다

LABELS = {1: "긍정", 0: "중립", -1: "부정"}

# score: 합계, label: 긍정/중립/부정, details: 단어별 계산 과정
Sentiment = namedtuple("Sentiment", "score label details")


class SentimentAnalyzer:
    """규칙을 하나씩 끌 수 있어서 적용 전후 성능을 비교할 수 있다."""

    def __init__(self, use_negation=True, use_double_negation=True, use_intensifier=True):
        self.use_negation = use_negation
        self.use_double_negation = use_double_negation
        self.use_intensifier = use_intensifier
        self.okt = Okt()

    def tokenize(self, text):
        """한글, 영문, 숫자만 남기고 기본형으로 나눈다. 조사는 버린다."""
        text = re.sub(r"[^가-힣a-z0-9\s]", " ", text.lower()).strip()
        if not text:
            return []
        return [word for word, pos in self.okt.pos(text, stem=True) if pos != "Josa"]

    def modifiers_before(self, tokens, i):
        """감성어 바로 앞에 이어진 강조어와 부정어를 모은다. 다른 단어가 나오면 멈춘다."""
        intensity, negated, words = 1.0, False, []
        for word in reversed(tokens[:i]):
            if word in INTENSIFIERS:
                intensity *= INTENSIFIERS[word]
            elif word in PRE_NEGATIONS:
                negated = True
            else:
                break
            words.insert(0, word)
        return min(intensity, MAX_INTENSITY), negated, words

    def negation_after(self, tokens, i):
        """감성어 뒤의 부정어를 찾는다. "좋지 않다", "감동이 없다", "추천하고 싶지 않다" """
        for j in range(i + 1, min(i + 4, len(tokens))):
            word = tokens[j]
            if word in POST_NEGATIONS:
                return word
            if word == "못" and tokens[j + 1:j + 2] == ["하다"]:    # "친절하지 못하다"
                return "못하다"
            if word not in LINK_WORDS:
                break
        return None

    def analyze(self, text):
        tokens = self.tokenize(text)
        total, details = 0.0, []

        for i, token in enumerate(tokens):
            if token not in LEXICON:
                continue
            score = LEXICON[token]
            intensity, negated_before, words = self.modifiers_before(tokens, i)
            after = self.negation_after(tokens, i)

            if self.use_intensifier:
                score *= intensity
            if self.use_negation:
                flips = int(negated_before) + int(after is not None)
                if flips == 2 and not self.use_double_negation:
                    flips = 1
                score *= NEGATION_FACTOR ** flips       # 두 번 뒤집으면 원래 부호로 돌아온다

            total += score
            phrase = " ".join(words + [token] + ([after] if after else []))
            details.append((phrase, LEXICON[token], round(score, 2)))

        total = round(total, 2)
        return Sentiment(total, LABELS[(total > 0) - (total < 0)], details)


if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    for sentence in ["좋다", "매우 좋다", "좋지 않다", "별로 안 좋아요", "안 좋지 않다", "감동이 없어요"]:
        print(sentence, "->", analyzer.analyze(sentence))
