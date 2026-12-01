# DecisionRAG PoC — 個人情報保護法令・ガイドライン × TypeSafe Jev

> **English summary.** A runnable reproduction of *Retriever-Free Retrieval: Navigating Documents
> with Decision Models* (DecisionRAG, [arXiv 2610.35868](https://arxiv.org/abs/2610.35868)) on Japanese
> privacy law: 8 statutes from the e-Gov API plus the Personal Information Protection Commission's
> guidelines and Q&A (2,408 passages, ~680k characters). A decision model (TypeSafe Jev) walks the
> document tree instead of a retriever; Claude writes the answer. Includes reproducible retrieval
> (single / multiple / no gold) and generation evals with pooled LLM judging and a held-out set.
> On 81 held-out questions DecisionRAG reaches Hit@1 0.94 (single gold) and 0.97 (multiple gold)
> vs BM25 0.45 / 0.53. Requires paid TypeSafe and Anthropic API keys. Not legal advice.

論文 [Retriever-Free Retrieval: Navigating Documents with Decision Models](https://arxiv.org/abs/2610.35868)
（DecisionRAG, Wan et al., 2026）の構成を、日本の法令とガイドラインで再現した PoC です。

BM25 や埋め込みの検索器を使わず、**Jev（TypeSafe の decision model）が文書の木を上から辿って**根拠を探します。
見つけた文書を Claude に渡して回答を生成します。

## 仕組み

```
question
  ├─ Jev: 131グループ（章・節など）を判定（候補ごとに Noul を1問、50件ずつ並列） → 上位8グループ
  ├─ Jev: その配下の条・節を判定                                              → 上位12件
  ├─ Jev: その配下のパッセージを判定                                          → 上位20件
  ├─ Jev: 上位10件を Choice で並べ替え ＋ 「答えがあるか」の Noul
  └─ Claude: 上位5件だけを根拠に、引用ラベル付きで回答
```

- 各階層では、質問と候補すべての説明文を1つのリクエストに入れ、候補ごとに「答えに必要な情報がここにあるか」を Noul で判定します。
- 上位k件だけを下の階層に展開します。除外した候補は戻りません（論文の Algorithm 1）。
- 問い合わせ時に、埋め込みや語彙のインデックスは使いません。

## 検索対象（2,408 パッセージ、約68万字）

| 種類 | 文書 | パッセージ | 文字数 |
|---|---|---|---|
| 法令（e-Gov API） | 個人情報保護法・施行令・施行規則、番号法・施行令、次世代医療基盤法・施行令・施行規則、特定電子メール法・施行規則、不正アクセス禁止法 | 1,356（項単位） | 約24万字 |
| ガイドライン（PPC の PDF） | 通則編、外国にある第三者への提供編、確認・記録義務編、仮名加工情報・匿名加工情報編 | 664（約600字ごとに分割） | 約24万字 |
| Q&A（PPC の PDF） | 「個人情報の保護に関する法律についてのガイドライン」に関するQ&A | 388（Q&A 1組ずつ） | 約14万字 |

木構造（131グループ → 946条・節 → 2,408パッセージ）は、文書の構造をそのまま使っています。

| 種類 | 第1階層 | 第2階層 | 第3階層 |
|---|---|---|---|
| 法令 | 章・節 | 条 | 項 |
| ガイドライン | 章 | 節 | 約600字のチャンク |
| Q&A | Q の章 | 同じトピックが続く範囲 | Q&A 1組 |

- 各ノードの説明文は Jev が展開するかを判断する材料です。
- 法令とガイドラインは見出しと条文の冒頭を、Q&A は収録している各質問の要旨を説明文にしています。
- ガイドラインの節は、PDF の目次で特定しています。本文から抽出したテキストでは見出し番号の多くが消えてしまうためです。

## 性能比較（jev-1.14.0 / claude-opus-5-5、ライブ実行）

### 検索

評価には2つのセットを使っています。

- **評価用セット（81問）**：開発中に一度も参照していない質問です。数値はこちらを基準にしてください。
- **開発用セット（110問）**：開発中の確認に使った質問です。

**評価用セット（81問）**

| | 件数 | 指標 | DecisionRAG | BM25 |
|---|---|---|---|---|
| 正解が1つ | 33 | Hit@1 | **0.94** [0.80, 0.98] | 0.45 |
| | | Recall@5 | **0.94** | 0.82 |
| | | MRR@10 | **0.94** | 0.62 |
| 正解が複数（2〜9件） | 30 | Hit@1 | **0.97** [0.83, 0.99] | 0.53 |
| | | Recall@5（正解の何割が上位5件にあるか） | **0.71** | 0.31 |
| | | AllGold@10（正解すべてが上位10件にあるか） | **0.50** | 0.07 |
| | | nDCG@10 | **0.85** | 0.40 |
| 正解なし | 18 | 「該当なし」と判断できた割合 | **15/18** | 判断できない |
| 正解あり | 63 | 誤って「該当なし」とした割合 | 0/63 | – |

**開発用セット（110問）**

| | 件数 | Hit@1 | Recall@5 | AllGold@10 | DecisionRAG「該当なし」 |
|---|---|---|---|---|---|
| 正解が1つ | 45 | **0.96** / 0.67 | **0.96** / 0.80 | **0.96** / 0.87 | – |
| 正解が複数 | 40 | **0.95** / 0.60 | **0.78** / 0.39 | **0.62** / 0.17 | – |
| 正解なし | 25 | – | – | – | 18/25 |

（各セルは DecisionRAG / BM25。[ ] は Wilson 法による95%信頼区間）

- Jev のリクエストは1問あたり約9回、費用は約 $0.0045 です。

### 生成（開発用セットから60問：正解あり45、正解なし15）

| 指標 | 結果 |
|---|---|
| 要点カバー率（全要点の平均。部分的な記述は0.5点） | 0.94 |
| 要点をすべて満たした回答 | 37/45（0.82）[0.69, 0.91] |
| 根拠のない主張を含まない回答（正解あり） | 42/45（0.93） |
| 正解ありの質問に「答えられない」と返した割合 | 1/45 |
| 正解文書が回答生成に渡された割合 | 44/45 |
| 正解文書が渡された場合に、その文書を引用した割合 | 44/44 |
| 正解なしの質問に「答えられない」と返した割合 | 15/15 |
| 根拠のない主張を含まない回答（正解なし） | 14/15 |
| 引用ラベルがすべて渡した文書に一致した割合 | 46/47 |
| レイテンシ（回答生成のみ、p50 / p90） | 8.6秒 / 12.1秒 |
| 回答1件あたりのコスト（Claude） | $0.025 |

## 考察

- **正解が複数ある質問で差が大きい**
  - 同じ論点が、法令・ガイドライン・Q&A のそれぞれに異なる言い回しで書かれています。
  - 文字の一致で探す BM25 は、そのうち一部しか拾えません（正解すべてが上位10件に入る割合：DecisionRAG 0.50、BM25 0.07）。
  - Jev は各候補が質問に答えているかを判断するため、文書の種類をまたいで正解を集められます。
- **正解が1つの質問では、順位の精度に差が出る**
  - BM25 も上位5件までには正解を含むことが多いものの（Recall@5 0.82）、1位に来る割合は 0.45 です。
  - DecisionRAG は 0.94 で、上位数件だけを回答生成に渡す構成と相性が良い結果です。
- **答えがないことを判断できる**
  - 最後の Choice と同じリクエストで「どれかが答えているか」を Noul で聞くことで、正解のない質問の 15/18 で「該当なし」と判断できました。
  - 正解のある質問を誤って「該当なし」としたことは 0/63 でした。
- **木の説明文の質が性能を左右する**
  - 除外したノードは戻らないため、第1階層の説明文が中身を表していないと、正しい章ごと除外されます。
  - Q&A の章は、トピック名だけでは中身が判断できないため、収録している各質問の要旨を説明文に含めています。
  - 論文も、説明文が貧弱な文書構造では検索が悪化することを限界として挙げています。
- **生成の失敗は主に検索側に由来する**
  - 正解文書が渡された場合、回答はその文書を引用しています（44/44）。
  - 根拠がない場合は推測せずに「答えられない」と返します。
  - 残る課題は、引用形式の揺れ（`【同 [6]】` のような書き方）と、まれな一般知識の補足です。
- **残っている課題**
  - 正解が複数ある質問で、正解すべてを上位10件に入れられたのは半数です。回答生成に渡す件数を増やすか、文書の種類ごとに枠を設けることが考えられます。
  - 「該当なし」の取りこぼし（3/18）は、紛らわしい質問で Noul の値が中間にとどまったケースです。

### 評価の限界

- 正解ラベルは Claude の判定で、人によるレビューは一部の抜粋にとどまります。
- 正解候補は DecisionRAG と BM25 の上位10件の和集合（プール）から判定しています。プールに含めていない検索方式とは公平に比べられません。
- 比較相手は文字 bigram の BM25 だけで、密ベクトル検索やリランカーとは比べていません（論文の Table 2 にはあります）。
- 件数は数十問単位で、信頼区間は広めです。
- 生成の評価は開発用セットの質問を使っており、各設定で1回ずつしか実行していません。
- 論文は Jev 1.13、ここでは 1.14 を使っています。文書規模も論文（数千〜268万段落）より小さく、この結果が大規模なコーパスにそのまま当てはまるとは限りません。

## 評価データの作り方

### 検索用（`data/eval/retrieval_set.jsonl`、`data/eval/heldout_retrieval_set.jsonl`）

1. **質問の下書き**（Claude）
   - **単一**：1つのパッセージから1問作ります。文体は4種類（素直、言い換え、具体的事項、業務場面）で、そのパッセージにしか書かれていない事例・条件・数値を問うよう指示しています。
   - **複数**：ガイドラインまたは Q&A のパッセージと、それが引用する条文（例：法第27条第1項）の組から、両方の情報が必要な質問を作ります。
   - **正解なし**：検索対象外の内容を問う質問を7つの観点で作ります（外国法、他の法分野、対象外の業法、条例、法令に数値の定めがない事項、統計、製品選定）。
2. **プール**：DecisionRAG の上位10件、BM25 の上位10件、下書きの元にしたパッセージを合わせます。
3. **判定**：Claude が、プール内の各パッセージを「答えている / 関連はある / 無関係」に分類します。
4. **ラベル付け**：「答えている」と判定された件数で分類します（0件 → 正解なし、1件 → 単一、2件以上 → 複数）。
   - 下書き時の意図ではなく、判定結果で決めています。このコーパスでは、ガイドラインが条文を引用し、Q&A が同じ論点を扱うため、単一のつもりで作った質問の多くが実際には複数の正解を持ちます。
5. **評価用セット**は、開発用セットとは別の乱数シードで作り、開発用セットで使ったパッセージや質問とは重ならないようにしています。

### 生成用（`data/eval/generation_set.jsonl`）

- 開発用セットから60問を選び、正解ありの質問には、正解文書だけから Claude が要点（1〜4個）と模範回答を作ります。
- このファイルは正解文書から作った要点を含むため、リポジトリには含めていません。`uv run decision-rag build-generation-set` で再作成できます（Claude の費用は約$0.6）。
- 採点は2段階です。
  - **Claude の判定**：要点ごとに covered / partial / missing、コンテキストに根拠のない主張の列挙、回答が「答えられない」趣旨かどうか。
  - **コードによる判定**：引用ラベルが渡した文書と一致するか、正解文書を引用しているか。

## 使い方

```bash
export UV_NO_EDITABLE=1
```

```bash
uv sync
```

```bash
cp .env.example .env
```

`.env` に `TYPESAFE_API_KEY` と `ANTHROPIC_API_KEY` を設定します。

```bash
uv run decision-rag ingest
```

```bash
uv run decision-rag ask "お客さんの名簿を、知り合いの会社に勝手に渡してもいいですか？" --trace
```

```bash
uv run decision-rag eval-retrieval data/eval/heldout_retrieval_set.jsonl
```

```bash
uv run decision-rag build-generation-set
```

```bash
uv run decision-rag eval-generation --run-name my-run
```

```bash
uv run decision-rag serve
```

API の `POST /v1/answers` に `{"question": "..."}` を送ると、探索結果と回答が返ります。

- 検索用の評価データを作り直す場合は `uv run decision-rag build-retrieval-set` を実行します（110問規模で Claude の費用は約$10）。
- Claude と Jev の呼び出しは、すべてリクエスト内容をキーにしてディスクに記録しています（`data/claude_cache/`、`data/jev_cache/`）。同じ内容の再実行には費用がかからず、どの判定も後から確認できます。

> この Mac では `.venv` 内のファイルに macOS の hidden フラグが付き、Python 3.11.12 以降が
> editable install の `.pth` を読み飛ばします。`UV_NO_EDITABLE=1` で通常インストールにして回避しています。

## 構成

| ファイル | 役割 |
|---|---|
| [ingest/egov.py](src/decision_rag/ingest/egov.py)・[ingest/ppc.py](src/decision_rag/ingest/ppc.py) | 法令の JSON と PPC の PDF を取り込み（目次で節を特定し、Q&A を1組ずつに分割） |
| [navigation/tree.py](src/decision_rag/navigation/tree.py) | 文書の木構造 |
| [navigation/navigator.py](src/decision_rag/navigation/navigator.py) | 論文の Algorithm 1（各階層で上位k件を残し、最後に Choice で並べ替え） |
| [navigation/generate.py](src/decision_rag/navigation/generate.py) | Claude による回答生成 |
| [evals/retrieval_set.py](src/decision_rag/evals/retrieval_set.py) | 検索評価データの作成（下書き → プール → 判定） |
| [evals/generation.py](src/decision_rag/evals/generation.py) | 生成評価データの作成、実行、採点 |
| [questions.py](src/decision_rag/questions.py) | Jev への質問文と探索予算（`NAV_BUDGET`） |
| [jev/client.py](src/decision_rag/jev/client.py) | Jev の呼び出し。全リクエストを記録・再生し、失敗は例外として扱う |

[decisions/](src/decision_rag/decisions/) には、Jev の判定と真理値表で法的結論（第三者提供の可否、漏えい等報告の要否）を出すサンプルも含めています（`decide` / `eval-decisions` コマンド）。

## テスト

```bash
uv run pytest
```

API キーなしで実行できます。

## データの出典と再配布

このリポジトリには、ソースコード、評価用の質問と正解パッセージ ID（`data/eval/*.jsonl`）だけを含めています。
法令・ガイドライン・Q&A の本文は含めていません。`uv run decision-rag ingest` を実行すると、利用者の手元で公式の配布元から取得します。

| データ | 出典 | 備考 |
|---|---|---|
| 個人情報保護法ほか8法令 | [e-Gov 法令検索 / 法令API v2](https://laws.e-gov.go.jp/)（デジタル庁） | 法令は著作権法第13条により権利の目的となりません |
| 個人情報保護法ガイドライン4編（通則編、外国にある第三者への提供編、第三者提供時の確認・記録義務編、仮名加工情報・匿名加工情報編） | [個人情報保護委員会](https://www.ppc.go.jp/personalinfo/legal/) | 取得時点の版を使用しています（ファイル名は [ingest/ppc.py](src/decision_rag/ingest/ppc.py) を参照） |
| 「個人情報の保護に関する法律についてのガイドライン」に関するQ&A | [個人情報保護委員会](https://www.ppc.go.jp/personalinfo/faq/APPI_QA/) | 同上 |
| 評価用の質問と正解ラベル | このリポジトリで Claude（claude-opus-5-5）により作成 | 作成手順は「評価データの作り方」を参照 |

**個人情報保護委員会のコンテンツについて**

- 個人情報保護委員会のウェブサイトのコンテンツは、[同サイトの利用規約](https://www.ppc.go.jp/notice/kiyaku/)により「公共データ利用規約（第1.0版）」（PDL1.0）に準拠した条件で利用できます。
  - 利用の条件は、出典の記載と、編集・加工した場合にその旨を記載することです。
- このリポジトリの評価用の質問（`data/eval/retrieval_set.jsonl`、`data/eval/heldout_retrieval_set.jsonl`）の一部は、次の資料をもとに Claude で作成した派生物です（2026年12月1日に利用）。
  - 出典：「個人情報の保護に関する法律についてのガイドライン」（通則編、外国にある第三者への提供編、第三者提供時の確認・記録義務編、仮名加工情報・匿名加工情報編）（個人情報保護委員会）（https://www.ppc.go.jp/personalinfo/legal/）を加工して作成
  - 出典：「「個人情報の保護に関する法律についてのガイドライン」に関するQ&A」（個人情報保護委員会）（https://www.ppc.go.jp/personalinfo/faq/APPI_QA/）を加工して作成
- これらの質問や回答は、個人情報保護委員会が作成したものではありません。

**API の出力について**

- Jev と Claude の出力（`data/jev_cache/`、`data/claude_cache/`）はリポジトリに含めていません。
- TypeSafe の [Master Customer Agreement](https://typesafe.ai/legal/mca) は、出力を使ったモデルの蒸留・模倣モデルの学習を禁じています（2.3(b)）。このリポジトリの評価データや結果を、そうした目的に使わないでください。

本文を含む派生ファイル（`data/corpus.jsonl`、`data/tree.json`、`data/eval/*_review.md`、`data/eval/generation_set.jsonl`）は、リポジトリを軽く保つため `.gitignore` で除外しています。
`ingest` と `build-*` コマンドで再作成できます。これらを公開する場合は、上記の出典と加工した旨を記載してください。

手法は Wan et al. (2026) の論文に基づく独自の実装で、論文著者や TypeSafe 社とは関係ありません。

## ライセンス

ソースコードは [MIT License](LICENSE) です。法令本文は著作権の対象外です。個人情報保護委員会のコンテンツには PDL1.0 が適用されます（上記のとおり）。

これは技術検証用の PoC であり、法的助言ではありません。
