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

## 検索対象（2,408 パッセージ、約68万字）

| 種類 | 文書 | パッセージ | 文字数 |
|---|---|---|---|
| 法令（e-Gov API） | 個人情報保護法・施行令・施行規則、番号法・施行令、次世代医療基盤法・施行令・施行規則、特定電子メール法・施行規則、不正アクセス禁止法 | 1,356（項単位） | 約24万字 |
| ガイドライン（PPC の PDF） | 通則編、外国にある第三者への提供編、確認・記録義務編、仮名加工情報・匿名加工情報編 | 664（約600字ごとに分割） | 約24万字 |
| Q&A（PPC の PDF） | 「個人情報の保護に関する法律についてのガイドライン」に関するQ&A | 388（Q&A 1組ずつ） | 約14万字 |

木構造（131グループ → 946条・節 → 2,408パッセージ）は、文書の構造をそのまま使っています。

- **法令**：章・節 → 条 → 項
- **ガイドライン**：章 → 節 → チャンク
  - 節の区切りは PDF の目次で特定しています。本文から抽出したテキストでは、見出し番号の多くが消えてしまうためです。
- **Q&A**：Q の章 → 同じトピック見出しが続く範囲 → Q&A 1組

## 評価結果（ライブ実行、jev-1.14.0 / claude-opus-5-5）

### 検索：検証用の新しい81問（改善後の数値を判断する際はこちらを使う）

この81問は、Q&A の木の説明文を改善する際に一度も見ていない質問です。
最初の110問で使ったパッセージや「正解なし」の質問とは重ならないように作りました。
正解候補のプールは、旧ツリーの DecisionRAG、新ツリーの DecisionRAG、BM25 の上位10件を合わせたものです。

| | 件数 | 指標 | DecisionRAG（新ツリー） | DecisionRAG（旧ツリー） | BM25 |
|---|---|---|---|---|---|
| 正解が1つ | 33 | Hit@1 | **0.94** [0.80, 0.98] | 0.85 | 0.45 |
| | | Recall@5 | **0.94** | 0.85 | 0.82 |
| 正解が複数 | 30 | Hit@1 | **0.97** | 0.93 | 0.53 |
| | | Recall@5 | **0.71** | 0.68 | 0.31 |
| | | AllGold@10 | **0.50** | 0.43 | 0.07 |
| 正解なし | 18 | 「該当なし」と判断できた割合 | **15/18** | 14/18 | 判断できない |
| 正解あり | 63 | 誤って「該当なし」とした割合 | 0/63 | 0/63 | – |

- **同じ質問で新旧ツリーを比べた結果**：新ツリーで正解できるようになった質問が3件（いずれも Q&A）、逆に正解できなくなった質問は0件でした。
  ただし件数が少なく、改善の幅は「確かにあるが小さい」程度です（3件対0件の符号検定で p≈0.25）。
- Jev のコストは1問あたり $0.0035 から $0.0045 に増えました。第1階層の説明文が長くなったためです。

### 検索：最初の110問（Q&A の問題を見つけるのに使ったセット）

| | 件数 | 指標 | 新ツリー | 旧ツリー | BM25 |
|---|---|---|---|---|---|
| 正解が1つ | 45 | Hit@1 | **0.96** | 0.73 | 0.67 |
| | | Recall@5 | **0.96** | 0.76 | 0.80 |
| 正解が複数 | 40 | Hit@1 | **0.95** | 0.90 | 0.60 |
| | | AllGold@10 | **0.62** | 0.60 | 0.17 |
| 正解なし | 25 | 「該当なし」と判断できた割合 | 18/25 | 19/25 | 判断できない |

- 旧ツリーで正解が1つの質問を取りこぼした原因は、11件中9件が「木の第1階層で Q&A の章ごと除外された」ことでした。
  - Q&A の章の説明文がトピック名の羅列（「ガイドラインQ&A Q13。トピック: …」）だけで、Jev が中身を判断できなかったためです。
  - 論文が限界として挙げている「説明文が貧弱だと検索が悪化する」にあたります。
- この110問は、問題を見つけるのに使ったセットです。新ツリーで正解できるようになった10件（正解できなくなった0件）は、改善を確認する数字としては割り引いて見てください。

**今回の変更**（[ingest/ppc.py](src/decision_rag/ingest/ppc.py)）

- Q&A の章とトピックのノードの説明文に、収録しているすべての質問の要旨を入れました（章は1問45字、トピックは1問80字まで）。
- 「(令和5年5月追加)」のような更新注記がトピック見出しと誤認され、トピックの区切りがずれていた問題を修正しました。
- パッセージ ID は変わっていないため、既存の評価データはそのまま使えます。変更前のツリーは手元の `data/tree_v1_baseline.json` に保存しています（ガイドライン・Q&A の抜粋を含むため、リポジトリには含めていません）。`--tree` オプションで再評価できます。

### 生成（60問：正解あり45、正解なし15）

| 指標 | 新ツリー | 旧ツリー |
|---|---|---|
| 要点カバー率（全要点の平均。部分的な記述は0.5点） | **0.94** | 0.83 |
| 要点をすべて満たした回答 | **37/45（0.82）** [0.69, 0.91] | 33/45（0.73） |
| 根拠のない主張を含まない回答（正解あり） | **42/45（0.93）** | 39/45（0.87） |
| 正解ありの質問に「答えられない」と返した割合 | **1/45** | 6/45 |
| 正解文書が回答生成に渡された割合 | **44/45** | 38/45 |
| 正解文書が渡された場合に、その文書を引用した割合 | 44/44 | 38/38 |
| 正解なしの質問に「答えられない」と返した割合 | 15/15 | 15/15 |
| 根拠のない主張を含まない回答（正解なし） | 14/15 | 15/15 |
| 引用ラベルがすべて渡した文書に一致した割合 | 46/47 | 48/50 |
| レイテンシ（p50 / p90） | **8.6秒 / 12.1秒** | 測定ミスで無効 |
| 回答1件あたりのコスト | $0.025 | $0.026 |

- **改善の大半は検索の改善によるもの**です。正解文書が回答生成に渡されるようになった質問が6件増え（減ったのは0件）、「答えられない」と返していた6件のうち5件が答えられるようになりました。
- 同じ質問で比べた結果（改善 / 悪化）
  - 要点をすべて満たす：4 / 0
  - 根拠のない主張がない：5 / 2
  - 不要に「答えられない」と返す：6 / 1
  - 生成は毎回同じ結果になるとは限らないため、小さな差には実行ごとのばらつきも含まれます（各設定1回ずつしか実行していません）。
- **注意**：この60問は最初の110問から選んでおり、検索の改善はそのセットを見ながら行ったものです。改善の根拠としては、検索側の新しい81問の結果を優先してください。
- 正解なしの質問で1件、根拠のない主張がありました。「SCC は欧州側（GDPR）の制度である」という一般知識を補ったものです。
- 引用の不一致は、`【同 [6]】`（「同上」の意味）や、ラベルに号番号を付け足した書き方によるものです。
- レイテンシは、前回の測定ミス（同時実行の順番待ちの時間まで含めていた）を修正して測り直しました。

## 評価データの作り方

### 検索用（`data/eval/retrieval_set.jsonl`）

1. **質問の下書き**（Claude）
   - **単一**：1つのパッセージから1問作ります。文体は4種類（素直、言い換え、具体的事項、業務場面）で、そのパッセージにしか書かれていない事例・条件・数値を問うよう指示しています。
   - **複数**：ガイドラインまたは Q&A のパッセージと、それが引用する条文（例：法第27条第1項）の組から、両方の情報が必要な質問を作ります。
   - **正解なし**：検索対象外の内容を問う質問を7つの観点で作ります（外国法、他の法分野、対象外の業法、条例、法令に数値の定めがない事項、統計、製品選定）。
2. **プール**：DecisionRAG の上位10件、BM25 の上位10件、下書きの元にしたパッセージを合わせます。
3. **判定**：Claude が、プール内の各パッセージを「答えている / 関連はある / 無関係」に分類します。
4. **ラベル付け**：「答えている」と判定された件数で分類します（0件 → 正解なし、1件 → 単一、2件以上 → 複数）。
   - 下書き時の意図ではなく、判定結果で決めています。単一のつもりで作った130問のうち79問は、実際には複数の正解がありました。

注意点：

- プールに入らなかったパッセージは判定されません（TREC と同じ方式です）。そのため、プールに含めていない第三の検索方式とは公平に比べられません。
- 正解ラベルは Claude の判定です。人によるレビュー用に、カテゴリ別の抜粋を `data/eval/retrieval_set_review.md` に出力します（正解文書の本文を含むため、リポジトリには含めていません）。

### 生成用（`data/eval/generation_set.jsonl`）

このファイルは正解文書から作った要点を含むため、リポジトリには含めていません。`uv run decision-rag build-generation-set` で再作成できます（Claude の費用は約$0.6）。

- 検索用データから60問を選び、正解ありの質問には、正解文書だけから Claude が要点（1〜4個）と模範回答を作ります。
- 採点は2段階です。
  - **Claude の判定**：要点ごとに covered / partial / missing、コンテキストに根拠のない主張の列挙、回答が「答えられない」趣旨かどうか。
  - **コードによる判定**：引用ラベルが渡した文書と一致するか、正解文書を引用しているか。
- 割合には95%信頼区間（Wilson）を付けています。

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

変更前のツリーと比べる場合は、次のように `--tree` を指定します。

```bash
uv run decision-rag eval-retrieval data/eval/heldout_retrieval_set.jsonl --tree data/tree_v1_baseline.json
```

```bash
uv run decision-rag eval-generation --run-name my-change
```

評価データを作り直す場合は、次の2つを実行します（下記と同じ件数の場合、Claude の費用は約$10です）。

```bash
uv run decision-rag build-retrieval-set
```

```bash
uv run decision-rag build-generation-set
```

Claude と Jev の呼び出しは、すべてリクエスト内容をキーにしてディスクに記録しています（`data/claude_cache/`、`data/jev_cache/`）。
同じ内容の再実行には費用がかからず、どの判定も後から確認できます。

## 構成

| ファイル | 役割 |
|---|---|
| [ingest/egov.py](src/decision_rag/ingest/egov.py)・[ingest/ppc.py](src/decision_rag/ingest/ppc.py) | 法令の JSON と PPC の PDF を取り込み（目次で節を特定し、Q&A を1組ずつに分割） |
| [navigation/navigator.py](src/decision_rag/navigation/navigator.py) | 論文の Algorithm 1（各階層で上位k件を残し、最後に Choice で並べ替え） |
| [navigation/generate.py](src/decision_rag/navigation/generate.py) | Claude による回答生成 |
| [evals/retrieval_set.py](src/decision_rag/evals/retrieval_set.py) | 検索評価データの作成（下書き → プール → 判定） |
| [evals/generation.py](src/decision_rag/evals/generation.py) | 生成評価データの作成、実行、採点 |
| [questions.py](src/decision_rag/questions.py) | Jev への質問文と探索予算（`NAV_BUDGET`：8グループ → 12節 → 20件 → Choice で10件 → 上位5件を回答生成へ） |

探索予算（`groups_kept` を5から8へ、`articles_kept` を10から12へ）は、文書の種類が増えたことに合わせ、評価の前に変更しました。評価結果を見て調整したものではありません。

## 次の改善候補（評価で見つかったもの）

1. ~~Q&A の章の説明文を改善する~~：対応済みです（上記の「今回の変更」を参照）。
2. **引用形式を守らせる**：「同上」の代わりに毎回ラベルを書くよう指示します。
3. **正解が複数ある質問への対応**：上位5件では正解を取り切れないことがあります（AllGold@10 が 0.60）。回答生成に渡す件数を増やすか、文書の種類ごとに枠を設けることが考えられます。

## テスト

```bash
uv run pytest
```

71件です。API キーなしで実行できます。

## 以前の PoC（判断層）

真理値表で法的結論を出すコンプライアンス判定（`decide` / `eval-decisions`、[decisions/](src/decision_rag/decisions/)）も残しています。
BM25 で検索する構成で、DecisionRAG ではありません。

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

本文を含む派生ファイル（`data/corpus.jsonl`、`data/tree*.json`、`data/eval/*_review.md`、`data/eval/generation_set.jsonl`）は、リポジトリを軽く保つため `.gitignore` で除外しています。
`ingest` と `build-*` コマンドで再作成できます。これらを公開する場合は、上記の出典と加工した旨を記載してください。

手法は Wan et al. (2026) の論文に基づく独自の実装で、論文著者や TypeSafe 社とは関係ありません。

## ライセンス

ソースコードは [MIT License](LICENSE) です。法令本文は著作権の対象外です。個人情報保護委員会のコンテンツには PDL1.0 が適用されます（上記のとおり）。

これは技術検証用の PoC であり、法的助言ではありません。
