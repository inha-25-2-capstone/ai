"""
Attention 기반 스탠스 분류 근거 분석 스크립트

학습된 KoBERT 모델이 어떤 단어/문장에 집중해서 스탠스를 예측했는지 분석
"""

import torch
import torch.nn as nn
from transformers import BertModel, AutoTokenizer
import json
import numpy as np

# 모델 클래스 정의 (학습 스크립트와 동일하게)
class StanceClassifierWithAttention(nn.Module):
    """KoBERT 기반 스탠스 분류 모델 (Attention 출력 포함)"""

    def __init__(self, n_classes=3, dropout=0.4, model_name='skt/kobert-base-v1'):
        super(StanceClassifierWithAttention, self).__init__()
        self.bert = BertModel.from_pretrained(model_name, output_attentions=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        pooled_output = outputs.pooler_output
        attentions = outputs.attentions  # 12 layers of attention

        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        return logits, attentions


def load_model_and_tokenizer(model_path, model_name='skt/kobert-base-v1'):
    """모델과 토크나이저 로드"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 토크나이저 로드
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    except:
        tokenizer = AutoTokenizer.from_pretrained('monologg/kobert')

    # 모델 로드
    model = StanceClassifierWithAttention(n_classes=3, dropout=0.4, model_name=model_name)

    # 학습된 가중치 로드 (strict=False로 attention 관련 차이 허용)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()

    return model, tokenizer, device


def analyze_attention(model, tokenizer, text, device, top_k=10):
    """텍스트에 대한 attention 분석"""

    # 토큰화
    encoding = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=512,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    # 예측 및 attention 추출
    with torch.no_grad():
        logits, attentions = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=1)

    # 예측 결과
    pred_label = torch.argmax(probs, dim=1).item()
    label_names = ['옹호', '중립', '비판']
    pred_stance = label_names[pred_label]
    confidence = probs[0][pred_label].item()

    # Attention 분석 (마지막 레이어, 모든 헤드 평균)
    # attentions: tuple of 12 layers, each (batch, heads, seq_len, seq_len)
    last_layer_attention = attentions[-1]  # (1, 12, seq_len, seq_len)

    # [CLS] 토큰이 다른 토큰들에 주는 attention (모든 헤드 평균)
    cls_attention = last_layer_attention[0, :, 0, :].mean(dim=0)  # (seq_len,)

    # 실제 토큰 (패딩 제외)
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    actual_length = attention_mask[0].sum().item()

    # 토큰별 attention 점수 (special tokens 제외)
    token_attention_pairs = []
    for i in range(1, actual_length - 1):  # [CLS], [SEP] 제외
        token = tokens[i]
        score = cls_attention[i].item()
        token_attention_pairs.append((token, score, i))

    # attention 점수 기준 정렬
    token_attention_pairs.sort(key=lambda x: x[1], reverse=True)

    # 상위 K개 토큰
    top_tokens = token_attention_pairs[:top_k]

    # 연속된 토큰들을 문구로 합치기 (subword 처리)
    evidence_phrases = extract_evidence_phrases(tokens, cls_attention.cpu().numpy(), actual_length, top_k=5)

    return {
        'predicted_stance': pred_stance,
        'predicted_label': pred_label,
        'confidence': confidence,
        'probabilities': {
            '옹호': probs[0][0].item(),
            '중립': probs[0][1].item(),
            '비판': probs[0][2].item()
        },
        'top_attention_tokens': [
            {'token': t, 'score': round(s, 4), 'position': p}
            for t, s, p in top_tokens
        ],
        'evidence_phrases': evidence_phrases
    }


def extract_evidence_phrases(tokens, attention_scores, actual_length, top_k=5, threshold_percentile=90):
    """높은 attention을 받은 연속 토큰들을 문구로 추출"""

    # 상위 attention 점수 임계값
    valid_scores = attention_scores[1:actual_length-1]  # [CLS], [SEP] 제외
    threshold = np.percentile(valid_scores, threshold_percentile)

    # 높은 attention 구간 찾기
    phrases = []
    current_phrase = []
    current_score = 0

    for i in range(1, actual_length - 1):
        token = tokens[i]
        score = attention_scores[i]

        if score >= threshold:
            # subword 처리 (##로 시작하는 토큰)
            if token.startswith('##'):
                if current_phrase:
                    current_phrase[-1] += token[2:]
                else:
                    current_phrase.append(token[2:])
            else:
                current_phrase.append(token)
            current_score = max(current_score, score)
        else:
            if current_phrase:
                phrase_text = ' '.join(current_phrase).replace(' ##', '')
                phrases.append({
                    'phrase': phrase_text,
                    'max_attention': round(float(current_score), 4)
                })
                current_phrase = []
                current_score = 0

    # 마지막 구간 처리
    if current_phrase:
        phrase_text = ' '.join(current_phrase).replace(' ##', '')
        phrases.append({
            'phrase': phrase_text,
            'max_attention': round(float(current_score), 4)
        })

    # attention 점수 기준 정렬 후 상위 K개
    phrases.sort(key=lambda x: x['max_attention'], reverse=True)
    return phrases[:top_k]


def visualize_attention_text(tokens, attention_scores, actual_length):
    """텍스트에 attention 강도 시각화 (콘솔 출력용)"""

    # 정규화
    valid_scores = attention_scores[1:actual_length-1]
    min_score = valid_scores.min()
    max_score = valid_scores.max()

    result = []
    for i in range(1, actual_length - 1):
        token = tokens[i]
        score = attention_scores[i]

        # 정규화된 점수 (0~1)
        normalized = (score - min_score) / (max_score - min_score + 1e-8)

        # 강도 표시 (█ 개수)
        bars = int(normalized * 5)

        if bars >= 4:
            marker = "████"
        elif bars >= 3:
            marker = "███"
        elif bars >= 2:
            marker = "██"
        elif bars >= 1:
            marker = "█"
        else:
            marker = ""

        if marker:
            result.append(f"[{token}]{marker}")
        else:
            result.append(token)

    return ' '.join(result)


def main():
    # 콘솔 인코딩 설정
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

    print("=" * 60)
    print("KoBERT 스탠스 분류 - Attention 기반 근거 분석")
    print("=" * 60)

    # 모델 로드
    model_path = 'saved_models/stance_classifier_20251126_060326.pth'
    print(f"\n모델 로딩: {model_path}")

    model, tokenizer, device = load_model_and_tokenizer(model_path)
    print(f"디바이스: {device}")
    print("모델 로드 완료!")

    # 분석할 기사 로드 (analysis_results에서)
    with open('data/analysis_results/stance_analysis_20251126_152907.json', 'r', encoding='utf-8') as f:
        articles = json.load(f)

    # 첫 번째 기사 분석
    article = articles[0]

    print(f"\n{'=' * 60}")
    print("분석 대상 기사")
    print("=" * 60)
    print(f"제목: {article['title']}")
    print(f"언론사: {article['press']['name']}")
    print(f"기존 분석 결과: {article['stance_analysis']['predicted_stance_kr']} "
          f"(confidence: {article['stance_analysis']['confidence']:.4f})")

    # Attention 분석
    print(f"\n{'=' * 60}")
    print("Attention 기반 분석 결과")
    print("=" * 60)

    result = analyze_attention(model, tokenizer, article['content'], device)

    print(f"\n예측 스탠스: {result['predicted_stance']}")
    print(f"신뢰도: {result['confidence']:.4f}")
    print(f"\n클래스별 확률:")
    for stance, prob in result['probabilities'].items():
        bar = "█" * int(prob * 20)
        print(f"  {stance}: {prob:.4f} {bar}")

    print(f"\n{'=' * 60}")
    print("판단 근거 (높은 Attention을 받은 핵심 문구)")
    print("=" * 60)

    for i, phrase in enumerate(result['evidence_phrases'], 1):
        print(f"\n{i}. \"{phrase['phrase']}\"")
        print(f"   attention score: {phrase['max_attention']:.4f}")

    print(f"\n{'=' * 60}")
    print("상위 Attention 토큰 (개별)")
    print("=" * 60)

    for item in result['top_attention_tokens'][:15]:
        bar = "█" * int(item['score'] * 100)
        print(f"  {item['token']:15s} : {item['score']:.4f} {bar}")

    # 다른 기사들도 분석
    print(f"\n\n{'=' * 60}")
    print("다른 기사 분석 결과 요약")
    print("=" * 60)

    for i, article in enumerate(articles[1:4], 2):  # 2~4번째 기사
        result = analyze_attention(model, tokenizer, article['content'], device)

        print(f"\n[기사 {i}] {article['title'][:40]}...")
        print(f"  예측: {result['predicted_stance']} ({result['confidence']:.4f})")
        print(f"  근거 문구:")
        for phrase in result['evidence_phrases'][:3]:
            print(f"    - \"{phrase['phrase'][:30]}...\" (att: {phrase['max_attention']:.4f})")


if __name__ == '__main__':
    main()
