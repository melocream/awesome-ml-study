# 📈 ML Study — 머신러닝·딥러닝 공부 자료 모음 (완전 처음부터 심화까지, 난이도별)

[![Last updated](https://img.shields.io/badge/last%20updated-2026--11--30-0a7f5b?style=flat-square)](https://github.com/melocream/awesome-ml-study/commits/main)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC--BY--4.0-lightgrey.svg?style=flat-square)](LICENSE)

> 수학이 무서운 완전 입문자부터 논문을 읽는 단계까지, **난이도별로** 국내외 자료를 나눠 담았습니다.
> 모든 링크는 실제로 열어 보고 살아 있는 것만 담았습니다. 다음 단계는 형제 저장소 **[awesome-llm-study](https://github.com/melocream/awesome-llm-study)** 로 이어집니다.

- 관리: 데이터가 답이다 · [@melocream](https://github.com/melocream)
- 원칙: **무료·1차 출처 우선**, 한 줄 코멘트로 "왜 봐야 하는지"만. 같은 내용이면 더 쉽고 실습이 있는 쪽을 고릅니다.

---

## English summary

A Korean-first, link-verified roadmap for learning machine learning, split by difficulty: 🟢 no background → 🔵 basics → 🟠 intermediate → 🔴 advanced. It covers math, Python data tools, classical ML, deep learning, Kaggle practice, MLOps, landmark papers and Korean resources, and continues into [awesome-llm-study](https://github.com/melocream/awesome-llm-study).

## 🚦 난이도 표시

| 표시        | 대상                          | 이런 분께                             |
| ----------- | ----------------------------- | ------------------------------------- |
| 🟢 **처음** | 사전지식 없음                 | 코딩·수학 몰라도 OK. "AI가 뭔지"부터  |
| 🔵 **기초** | 고교 수학 + 파이썬 조금       | 직접 코드를 돌려 보고 싶은 분         |
| 🟠 **중급** | 대학 1–2학년 수학 + 코딩 익숙 | 원리를 수식으로 이해하고 싶은 분      |
| 🔴 **심화** | 연구·대학원 수준              | 논문을 읽고 직접 모델을 설계하려는 분 |

시간은 **첫 회독·1회 실습**의 대략적 투자량, **참고용**은 필요할 때 찾아보는 자료입니다.

## 🗺️ 나에게 맞는 경로

| 나는…                              | 이 순서로                                                                                                                                                           | 기간    |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| **완전 처음** (비전공·문과·수포자) | 🟢 [AI 개념](#0--ai가-뭔지부터) → 🟢 [수학 다시 보기](#1--수학) → 🟢 [파이썬 첫걸음](#2--파이썬--데이터-도구) → 🔵 [생활코딩·Kaggle Intro to ML](#3--고전-머신러닝) | 1–2개월 |
| **개발자·이공계**                  | 🔵 [수학 핵심](#1--수학) → 🔵 [ML Crash Course](#3--고전-머신러닝) → 🔵 [fast.ai](#4--딥러닝) → 🔵 [캐글 첫 제출](#5--실전--캐글--프로젝트)                         | 2–3개월 |
| **원리까지 깊게**                  | 🟠 [ML 수학](#1--수학) → 🟠 [ISLP·d2l.ai](#3--고전-머신러닝) → 🔴 [CS229·CS231n](#4--딥러닝) → 🔴 [핵심 논문](#7--핵심-논문)                                        | 4–6개월 |
| **다 끝냈다면**                    | [awesome-llm-study](https://github.com/melocream/awesome-llm-study) — LLM·에이전트·RAG                                                                              | —       |

## 목차

- [AI 개념](#0--ai가-뭔지부터) · [수학](#1--수학) · [파이썬·데이터](#2--파이썬--데이터-도구) · [고전 ML](#3--고전-머신러닝) · [딥러닝](#4--딥러닝)
- [실전·캐글](#5--실전--캐글--프로젝트) · [MLOps](#6-️-mlops--배포) · [핵심 논문](#7--핵심-논문) · [직관·시각화](#8--직관--시각화) · [다음 단계](#9-️-다음-단계)

---

## 0. 🌱 AI가 뭔지부터

> 코드도 수식도 없이 **"머신러닝이 뭘 하는 건지"** 감 잡기.

**🟢 처음**

- 🟢 · 6시간 · [AI For Everyone — Andrew Ng (Coursera)](https://www.coursera.org/learn/ai-for-everyone) · 비개발자를 위한 AI 입문. 코딩 없음 · 💳 유료 구독(일부 강의 무료 미리보기, 재정 지원 신청 가능)
- 🟢 · 15시간 · [Elements of AI — 헬싱키대](https://www.elementsofai.com/) · 수학·코딩 없이 AI 원리를 배우는 무료 온라인 코스
- 🟢 · 3시간 · [3Blue1Brown — Neural Networks](https://www.3blue1brown.com/topics/neural-networks) · 신경망이 숫자를 알아보는 과정을 애니메이션으로
- 🟢 · 10분 · [TensorFlow Playground](https://playground.tensorflow.org/) · 브라우저에서 신경망을 직접 만져 보기. 버튼만 눌러도 감이 옴

## 1. 📐 수학

> 증명보다 **그림으로 이해**가 먼저. 막히면 그때 돌아와서 보면 됩니다.

**🟢 처음 — 수학 다시 보기**

- 🟢 · 참고용 · [칸아카데미 한국어](https://ko.khanacademy.org/) · 중고등 수학(함수·그래프·확률)을 한국어 영상과 연습 문제로 복습
- 🟢 · 참고용 · [Khan Academy — Statistics and Probability](https://www.khanacademy.org/math/statistics-probability) · 평균·분산·확률 기초 (영어, 자막)
- 🟢 · 10시간 · [Seeing Theory — Brown University](https://seeing-theory.brown.edu/) · 확률·통계를 인터랙티브 그림으로 만지며 배우기
- 🟢 · 참고용 · [StatQuest with Josh Starmer (YouTube)](https://www.youtube.com/@statquest) · 통계·ML 개념을 짧고 쉽게. "이게 뭐지?" 싶을 때 찾아보기

**🔵 기초 — ML에 쓰는 수학 핵심**

- 🔵 · 3시간 · [3Blue1Brown — Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) · 벡터·행렬·고유값을 애니메이션으로. ML 수학의 출발점
- 🔵 · 3시간 · [3Blue1Brown — Essence of Calculus](https://www.3blue1brown.com/topics/calculus) · 미분·연쇄법칙을 직관으로 (역전파 이해의 바탕)
- 🔵 · 참고용 · [공돌이의 수학정리노트](https://angeloyeo.github.io/) · 선형대수·통계를 그림과 함께 한국어로 정리한 블로그

**🟠 중급 — ML 수학 제대로**

- 🟠 · 40시간 · [Mathematics for ML and Data Science — DeepLearning.AI (Coursera)](https://www.coursera.org/specializations/mathematics-for-machine-learning-and-data-science) · ML용 선형대수·미적분·확률을 파이썬 실습과 함께 · 💳 유료 구독(재정 지원 신청 가능)
- 🟠 · 40시간 · [MIT 18.06 Linear Algebra — Gilbert Strang](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/) · 선형대수의 전설적인 강의 (무료)
- 🟠 · 40시간 · [MIT 6.041 Probabilistic Systems Analysis (OCW)](https://ocw.mit.edu/courses/6-041sc-probabilistic-systems-analysis-and-applied-probability-fall-2013/) · 확률론 명강의. 강의 영상·문제·풀이 무료

**🔴 심화**

- 🔴 · 참고용 · [Mathematics for Machine Learning (책, 무료 PDF)](https://mml-book.github.io/) · ML 수학을 한 권으로. 교과서처럼 찾아보기
- 🔴 · 참고용 · [Convex Optimization — Boyd & Vandenberghe (무료 PDF)](https://web.stanford.edu/~boyd/cvxbook/) · 최적화 이론의 정석

## 2. 🐍 파이썬 · 데이터 도구

> 모델보다 **데이터를 다루는 시간**이 훨씬 깁니다.

**🟢 처음**

- 🟢 · 참고용 · [생활코딩](https://opentutorials.org/course/1) · 프로그래밍 첫걸음을 한국어로. 파이썬 수업부터
- 🟢 · 5시간 · [Kaggle Learn — Python](https://www.kaggle.com/learn/python) · 설치 없이 브라우저에서 바로 실습

**🔵 기초**

- 🔵 · 5시간 · [Kaggle Learn — Pandas · Data Visualization](https://www.kaggle.com/learn) · 데이터 정리·시각화를 짧은 실습으로
- 🔵 · 1시간 · [NumPy — Absolute Basics for Beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) · 배열 연산 기초, 공식 문서
- 🔵 · 참고용 · [pandas — Getting Started Tutorials](https://pandas.pydata.org/docs/getting_started/intro_tutorials/index.html) · 자주 쓰는 데이터 처리 패턴을 공식 예제로

**🟠 중급**

- 🟠 · 20시간 · [Python for Data Analysis, 3E — Wes McKinney (무료 웹판)](https://wesmckinney.com/book/) · pandas를 만든 사람이 쓴 데이터 분석 교과서

## 3. 📊 고전 머신러닝

> 표 데이터 문제의 대부분은 아직도 **트리 앙상블**이 강합니다. 딥러닝 전에 꼭 익히세요.

**🔵 기초 — 첫 모델 만들기**

- 🔵 · 3시간 · [Kaggle Learn — Intro to Machine Learning](https://www.kaggle.com/learn/intro-to-machine-learning) · 결정 트리로 첫 예측 모델까지 몇 시간 만에
- 🔵 · 참고용 · [생활코딩 — 머신러닝 수업](https://opentutorials.org/course/4548) · 머신러닝이 뭔지 한국어로 아주 쉽게 (코딩 없이 시작)
- 🔵 · 20시간 · [Microsoft — ML for Beginners](https://github.com/microsoft/ML-For-Beginners) · 12주 26강 무료 커리큘럼, 퀴즈·과제 포함 (한국어 번역 있음)
- 🔵 · 15시간 · [Google — Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) · 회귀·분류·과적합·임베딩까지 실습 포함
- 🔵 · 30시간 · [혼자 공부하는 머신러닝+딥러닝 — 예제 코드](https://github.com/rickiepark/hg-mldl) · 국내 대표 입문서의 실습 노트북 (코랩에서 바로)

**🟠 중급 — 원리와 평가**

- 🟠 · 60시간 · [Machine Learning Specialization — Andrew Ng (Coursera)](https://www.coursera.org/specializations/machine-learning-introduction) · 가장 유명한 ML 입문 강의의 최신판 · 💳 유료 구독(재정 지원 신청 가능)
- 🟠 · 40시간 · [An Introduction to Statistical Learning (ISLP, 무료)](https://www.statlearning.com/) · 통계적 학습의 정석 교과서. 파이썬판·강의 영상 무료
- 🟠 · 60시간 · [핸즈온 머신러닝 3판 — 한국어 예제 코드](https://github.com/rickiepark/handson-ml3) · 사이킷런·케라스로 ML 전반을 다루는 베스트셀러 실습
- 🟠 · 참고용 · [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html) · 알고리즘별 설명과 예제가 있는 최고의 실전 레퍼런스
- 🟠 · 참고용 · [XGBoost Documentation](https://xgboost.readthedocs.io/) · 표 데이터 대회 단골 모델의 공식 문서

**🔴 심화**

- 🔴 · 40시간 · [Stanford CS229 — Machine Learning](https://cs229.stanford.edu/) · 수식으로 깊게. 강의 노트가 특히 좋음

## 4. 🧠 딥러닝

> **코드로 먼저 돌려 보고, 이론은 나중에** 채우는 순서를 추천합니다.

**🔵 기초**

- 🔵 · 20시간 · [모두를 위한 딥러닝 — 김성훈](https://hunkim.github.io/ml/) · 한국어 딥러닝 입문의 고전, 개념 다지기용
- 🔵 · 30시간 · [fast.ai — Practical Deep Learning for Coders](https://course.fast.ai/) · 첫 수업부터 모델을 돌리는 실전형 무료 강의
- 🔵 · 20시간 · [Microsoft — AI for Beginners](https://github.com/microsoft/AI-For-Beginners) · 12주 24강 신경망·CNN·NLP 입문 커리큘럼
- 🔵 · 10시간 · [MIT 6.S191 — Introduction to Deep Learning](http://introtodeeplearning.com/) · 매년 갱신되는 MIT 단기 입문 강의
- 🔵 · 참고용 · [PyTorch Tutorials](https://pytorch.org/tutorials/) · 공식 튜토리얼. "Learn the Basics"부터

**🟠 중급**

- 🟠 · 60시간 · [Dive into Deep Learning (d2l.ai)](https://d2l.ai/) · 모든 개념이 실행 가능한 코드와 함께 (PyTorch)
- 🟠 · 40시간 · [Understanding Deep Learning — Simon Prince (무료 PDF)](https://udlbook.github.io/udlbook/) · 그림이 풍부한 최신 딥러닝 교과서
- 🟠 · 참고용 · [혁펜하임 — AI & 딥러닝 강의 (YouTube)](https://www.youtube.com/@hyukppen) · 딥러닝 이론을 수식까지 한국어로 차근차근

**🔴 심화**

- 🔴 · 40시간 · [Stanford CS231n — Deep Learning for Computer Vision](https://cs231n.stanford.edu/) · CNN·비전의 정석 강의. 과제가 특히 좋음
- 🔴 · 참고용 · [Deep Learning — Goodfellow, Bengio, Courville (무료 웹판)](https://www.deeplearningbook.org/) · 이론의 고전. 찾아보기용

## 5. 🏆 실전 · 캐글 · 프로젝트

> 강의 10개보다 **대회 하나를 끝까지 제출**하는 게 더 많이 남습니다.

- 🔵 · 3시간 · [Kaggle — Titanic 입문 대회](https://www.kaggle.com/competitions/titanic) · 첫 제출까지 해 보는 국민 입문 대회
- 🟠 · 참고용 · [Kaggle Competitions](https://www.kaggle.com/competitions) · 끝난 대회의 상위 노트북·토론 읽기가 최고의 공부
- 🟠 · 20시간 · [Made With ML — Goku Mohandas](https://madewithml.com/) · 모델을 "제품"으로 만드는 설계·테스트·배포를 코드로
- 🟠 · 참고용 · [Machine Learning Interviews Book — Chip Huyen](https://huyenchip.com/ml-interviews-book/) · ML 직무 면접 질문과 개념 정리 (무료)

## 6. ⚙️ MLOps · 배포

> 노트북 밖으로 꺼내는 순간 생기는 문제들: 데이터 버전, 재현성, 모니터링.

- 🟠 · 1시간 · [Rules of Machine Learning — Google](https://developers.google.com/machine-learning/guides/rules-of-ml) · 구글 실무자가 정리한 ML 시스템 설계 규칙
- 🟠 · 40시간 · [ML Zoomcamp — DataTalks.Club](https://github.com/DataTalksClub/machine-learning-zoomcamp) · 무료 코호트 강의. 학습부터 배포까지 과제 중심
- 🔴 · 40시간 · [MLOps Zoomcamp — DataTalks.Club](https://github.com/DataTalksClub/mlops-zoomcamp) · 실험 추적·오케스트레이션·모니터링 실습
- 🔴 · 참고용 · [Full Stack Deep Learning](https://fullstackdeeplearning.com/) · 딥러닝 제품을 만드는 전 과정 강의 아카이브

## 7. 📄 핵심 논문

> 🟠~🔴. 전부 읽을 필요는 없습니다. **초록 + 그림 + 결론**만 읽어도 흐름이 잡힙니다.

- [ImageNet Classification with Deep CNNs — AlexNet (2012)](https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) · 딥러닝 붐의 시작
- [Dropout (2014)](https://jmlr.org/papers/v15/srivastava14a.html) · 과적합을 막는 가장 단순하고 강력한 방법
- [Adam: A Method for Stochastic Optimization (2014)](https://arxiv.org/abs/1412.6980) · 지금도 기본값인 옵티마이저
- [Batch Normalization (2015)](https://arxiv.org/abs/1502.03167) · 깊은 신경망 학습을 안정시킨 기법
- [Deep Residual Learning — ResNet (2015)](https://arxiv.org/abs/1512.03385) · 아주 깊은 네트워크를 가능하게 한 잔차 연결
- [XGBoost: A Scalable Tree Boosting System (2016)](https://arxiv.org/abs/1603.02754) · 표 데이터 최강 모델의 원리
- [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) · 트랜스포머. 여기서부터는 [awesome-llm-study](https://github.com/melocream/awesome-llm-study)로

## 8. 🎨 직관 · 시각화

- 🟢 · 10분 · [TensorFlow Playground](https://playground.tensorflow.org/) · 층·뉴런 수를 바꿔 가며 신경망 학습을 눈으로
- 🔵 · 참고용 · [테디노트 TeddyNote (YouTube)](https://www.youtube.com/@teddynote) · 파이썬·데이터 분석·AI 실전을 한국어로
- 🟠 · 참고용 · [Distill](https://distill.pub/) · 인터랙티브 그림으로 ML 개념을 설명한 논문 아카이브

## 9. ➡️ 다음 단계

- **[awesome-llm-study](https://github.com/melocream/awesome-llm-study)** — 트랜스포머, LLM, 에이전트·MCP, RAG, 평가·서빙까지
- **[claude-youtube-kit](https://github.com/melocream/claude-youtube-kit)** — 배운 걸 바로 써 보기: 클로드 코드로 반복 작업 자동화

## 🤝 기여

좋은 자료를 알고 계신다면 PR이나 이슈로 알려 주세요. 형식: `- 🟢 · 시간 · [제목](링크) · 왜 봐야 하는지 한 줄`. 링크는 직접 열어 본 것만 받습니다.

---

## 데이터가 답이다 더 보기

- 📺 유튜브 · 데이터가 답이다 — https://www.youtube.com/@데이터가답이다
- 📊 네이버 프리미엄콘텐츠 · 데이터가 답이다 연구소 — https://contents.premium.naver.com/answerindata/answerindatalab
- 🤖 마블로 베타 신청 (AI 에이전트 팀 관제 플랫폼) — https://marblo.app/founders
- 📢 공개 텔레그램 채널 — https://t.me/AnswerInData

자료 목록: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
