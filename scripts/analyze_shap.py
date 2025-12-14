"""
SHAP 기반 스탠스 분류 근거 분석 스크립트

SHAP (SHapley Additive exPlanations)을 사용하여
모델이 어떤 단어/문구 때문에 특정 스탠스로 분류했는지 분석
"""

import torch
import torch.nn as nn
from transformers import BertModel, AutoTokenizer
import json
import numpy as np
import sys
import io

# 콘솔 인코딩 설정
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 모델 클래스 정의
class StanceClassifier(nn.Module):
    def __init__(self, n_classes=3, dropout=0.4, model_name='skt/kobert-base-v1'):
        super(StanceClassifier, self).__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits


def load_model(model_path, model_name='skt/kobert-base-v1'):
    """모델과 토크나이저 로드"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    except:
        tokenizer = AutoTokenizer.from_pretrained('monologg/kobert')

    model = StanceClassifier(n_classes=3, dropout=0.4, model_name=model_name)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    return model, tokenizer, device


def get_word_importance_by_occlusion(model, tokenizer, text, device, target_class=None):
    """
    Occlusion 기반 단어 중요도 분석

    각 단어를 [MASK]로 가리고 예측 변화를 측정
    → 예측이 크게 변하면 그 단어가 중요했다는 의미
    """

    # 원본 예측
    encoding = tokenizer.encode_plus(
        text, add_special_tokens=True, max_length=512,
        padding='max_length', truncation=True,
        return_attention_mask=True, return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        original_logits = model(input_ids, attention_mask)
        original_probs = torch.softmax(original_logits, dim=1)[0]

    if target_class is None:
        target_class = torch.argmax(original_probs).item()

    original_prob = original_probs[target_class].item()

    # 토큰 가져오기
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    actual_length = attention_mask[0].sum().item()

    # 각 토큰을 마스킹하고 중요도 계산
    importance_scores = []

    mask_token_id = tokenizer.mask_token_id if tokenizer.mask_token_id else tokenizer.unk_token_id

    for i in range(1, actual_length - 1):  # [CLS], [SEP] 제외
        # 토큰 마스킹
        masked_input_ids = input_ids.clone()
        masked_input_ids[0, i] = mask_token_id

        with torch.no_grad():
            masked_logits = model(masked_input_ids, attention_mask)
            masked_probs = torch.softmax(masked_logits, dim=1)[0]

        masked_prob = masked_probs[target_class].item()

        # 중요도 = 원본 확률 - 마스킹 후 확률
        # 양수면: 이 토큰이 해당 클래스 예측에 기여
        # 음수면: 이 토큰이 해당 클래스 예측을 방해
        importance = original_prob - masked_prob

        importance_scores.append({
            'token': tokens[i],
            'position': i,
            'importance': importance,
            'original_prob': original_prob,
            'masked_prob': masked_prob
        })

    return importance_scores, target_class, original_probs


def merge_subword_importance(importance_scores):
    """Subword 토큰들을 합쳐서 단어 단위 중요도 계산"""

    merged = []
    current_word = ""
    current_importance = 0
    current_count = 0

    for item in importance_scores:
        token = item['token']
        importance = item['importance']

        # Subword 처리 (##, ▁ 등)
        if token.startswith('##'):
            current_word += token[2:]
            current_importance += importance
            current_count += 1
        elif token.startswith('▁'):
            # 이전 단어 저장
            if current_word:
                merged.append({
                    'word': current_word,
                    'importance': current_importance / max(current_count, 1),
                    'total_importance': current_importance
                })
            # 새 단어 시작
            current_word = token[1:] if len(token) > 1 else token
            current_importance = importance
            current_count = 1
        else:
            # 이전 단어 저장
            if current_word and not current_word.startswith('▁'):
                merged.append({
                    'word': current_word,
                    'importance': current_importance / max(current_count, 1),
                    'total_importance': current_importance
                })
            current_word = token
            current_importance = importance
            current_count = 1

    # 마지막 단어 저장
    if current_word:
        merged.append({
            'word': current_word,
            'importance': current_importance / max(current_count, 1),
            'total_importance': current_importance
        })

    # 특수문자, 짧은 토큰 필터링
    filtered = [
        item for item in merged
        if len(item['word']) > 1
        and not all(c in '.,!?"\'-:;()[]{}' for c in item['word'])
        and item['word'] not in ['[UNK]', '[PAD]', '[CLS]', '[SEP]']
    ]

    return filtered


def analyze_article(model, tokenizer, text, device):
    """기사 분석 및 근거 추출"""

    label_names = ['옹호', '중립', '비판']

    # 중요도 분석
    importance_scores, pred_class, probs = get_word_importance_by_occlusion(
        model, tokenizer, text, device
    )

    # Subword 병합
    word_importance = merge_subword_importance(importance_scores)

    # 중요도 기준 정렬
    positive_words = sorted(
        [w for w in word_importance if w['importance'] > 0.001],
        key=lambda x: x['importance'],
        reverse=True
    )[:15]

    negative_words = sorted(
        [w for w in word_importance if w['importance'] < -0.001],
        key=lambda x: x['importance']
    )[:10]

    return {
        'predicted_stance': label_names[pred_class],
        'predicted_label': pred_class,
        'probabilities': {
            '옹호': probs[0].item(),
            '중립': probs[1].item(),
            '비판': probs[2].item()
        },
        'supporting_words': positive_words,  # 예측을 지지하는 단어
        'opposing_words': negative_words,     # 예측에 반하는 단어
    }


def main():
    print("=" * 70)
    print("SHAP-like Occlusion 기반 스탠스 분류 근거 분석")
    print("=" * 70)
    print("\n[원리] 각 단어를 가렸을 때 예측이 얼마나 변하는지 측정")
    print("       → 변화가 크면 그 단어가 판단에 중요했다는 의미\n")

    # 모델 로드
    model_path = 'saved_models/stance_classifier_20251126_060326.pth'
    print(f"모델 로딩: {model_path}")
    model, tokenizer, device = load_model(model_path)
    print(f"디바이스: {device}")
    print("모델 로드 완료!\n")

    # 분석할 기사 로드
    with open('data/analysis_results/stance_analysis_20251126_152907.json', 'r', encoding='utf-8') as f:
        articles = json.load(f)

    # 여러 기사 분석
    for idx, article in enumerate(articles[:3], 1):
        print("=" * 70)
        print(f"[기사 {idx}]")
        print("=" * 70)
        print(f"제목: {article['title']}")
        print(f"언론사: {article['press']['name']}")

        # 분석 실행
        print("\n분석 중... (각 단어별로 마스킹 테스트)")
        result = analyze_article(model, tokenizer, article['content'][:1000], device)  # 앞 1000자만

        print(f"\n[예측 결과]")
        print(f"  스탠스: {result['predicted_stance']}")
        print(f"  확률 분포:")
        for stance, prob in result['probabilities'].items():
            bar = "#" * int(prob * 30)
            print(f"    {stance}: {prob:.4f} {bar}")

        print(f"\n[판단 근거 - 이 단어들이 '{result['predicted_stance']}' 예측에 기여]")
        if result['supporting_words']:
            for i, word in enumerate(result['supporting_words'][:10], 1):
                importance = word['importance']
                bar = "+" * min(int(importance * 100), 20)
                print(f"  {i:2d}. {word['word']:15s} : +{importance:.4f} {bar}")
        else:
            print("  (유의미한 단어 없음)")

        print(f"\n[반대 근거 - 이 단어들은 다른 스탠스를 지지]")
        if result['opposing_words']:
            for i, word in enumerate(result['opposing_words'][:5], 1):
                importance = word['importance']
                bar = "-" * min(int(abs(importance) * 100), 20)
                print(f"  {i:2d}. {word['word']:15s} : {importance:.4f} {bar}")
        else:
            print("  (유의미한 단어 없음)")

        print()


if __name__ == '__main__':
    main()
