# Звіт до лабораторної роботи № 4: Алгоритми пошуку та end-to-end RAG (`CS-SimpleWiki RAG`)

Автор: Кривошапко Сергій Сергійович, гр. ІПЗм-26-2  
Репозиторій: [`rag-project-kryvoshapko`](https://github.com/NureKryvoshapkoSerhii/rag-project-kryvoshapko) (теґ `lab-4`)

---

## 1. Реалізовані компоненти системи

- **Щільний пошук (`src/retrieval/dense.py`):** клас `DenseRetriever` і функція `dense_search(query, top_k=10)` над індексом ChromaDB із ЛБ-3 (`all-MiniLM-L6-v2`, 2 225 векторів, 384d, `cosine`).
- **Розріджений пошук BM25 (`src/retrieval/bm25.py`):** клас `BM25Retriever` (`rank_bm25.BM25Okapi`) і функція `bm25_search(query, top_k=10)` над тим самим корпусом (`title + text`), токенізатор зберігає технічні терміни (`c++`, `c#`, `f00fc7c8`).
- **Гібридний пошук RRF (`src/retrieval/hybrid.py`):** функція `reciprocal_rank_fusion(..., k=60, top_k=5)` і клас `HybridRetriever`, що зливає top-10 видачі Dense та BM25 за формулою `RRF(d) = sum(1 / (60 + rank_i(d)))`.
- **Генерація через Ollama (`src/generation/generator.py`):** локальний сервер Ollama (0.40.21) із моделлю `qwen2.5:3b` (`temperature = 0.1`), промпт містить top-5 знайдених чанків, вимогу цитувати точні `[chunk_id]` та інструкцію чесної відмови за нестачі контексту.
- **Контракт цитування (`src/generation/validator.py`):** парсинг цитат `extract_citations()`, перевірка належності всіх ID до знайдених чанків `validate_output()`, одна повторна спроба (`retry`) при порушенні та безпечний fallback `fallback_uncertain`.
- **Єдиний CLI (`src/cli.py`):** приймає запит із командного рядка, підтримує текстовий вивід, `--json`, `--output`, `--compare` та `--demo`.

---

## 2. Порівняння Dense, BM25 та гібридного RRF

Результати на оцінювальному наборі `tests/eval-set.jsonl` (20 запитів):

| Алгоритм пошуку | Recall@5 | Recall@10 | Doc Recall@5 | MRR@10 | Сер. час (мс) |
|---|---:|---:|---:|---:|---:|
| Dense (ChromaDB) | 95.0% (19/20) | 100.0% (20/20) | 100.0% | 0.8655 | 27.16 |
| BM25 (`rank_bm25`) | 95.0% (19/20) | 100.0% (20/20) | 100.0% | 0.9056 | 12.80 |
| **Hybrid RRF (`k=60`)** | **100.0% (20/20)** | **100.0% (20/20)** | **100.0%** | **0.9042** | **39.96** |

![Порівняння Dense, BM25 та Hybrid RRF](../../docs/lab4_retrieval_comparison.png)

Ключовий ефект RRF: на складному запиті `q02` (`Compiler c001`) окремо Dense поставив цільовий чанк на `#7`, BM25 – на `#9`, а RRF об'єднав їхні ранги та підняв чанк на `#4`, довівши `Recall@5` до **100.0%**.

### Порівняння видачі на 5 прикладах

| № | Запит | Топ-1 Dense | Топ-1 BM25 | Топ-2 Hybrid RRF |
|---|---|---|---|---|
| 1 | Inside a compiler, what happens after source code is turned into tokens and before optimization? | `simplewiki_3742_c000` (Compiler) | `simplewiki_3742_c000` (Compiler) | #1 `simplewiki_3742_c000` (Compiler); #2 `simplewiki_3742_c002` (Compiler) |
| 2 | What is the Pentium F00F bug and instruction F00FC7C8? | `simplewiki_321105_c000` (Pentium F00F bug) | `simplewiki_321105_c000` (Pentium F00F bug) | #1 `simplewiki_321105_c000` (Pentium F00F bug); #2 `simplewiki_61917_c002` (Software bug) |
| 3 | What system works like the Internet's telephone book to turn names into numeric addresses? | `simplewiki_2024_c001` (IP address) | `simplewiki_527018_c000` (Internet Assigned Numbers Authority) | #1 `simplewiki_527018_c000` (Internet Assigned Numbers Authority); #2 `simplewiki_164363_c000` (Domain Name System) |
| 4 | How do websites use small browser text files to keep shopping carts between visits? | `simplewiki_912_c000` (Web browser) | `simplewiki_66923_c000` (HTTP cookie) | #1 `simplewiki_66923_c000` (HTTP cookie); #2 `simplewiki_101295_c000` (File format) |
| 5 | What three guarantees are described by Eric Brewer's CAP theorem in distributed databases? | `simplewiki_39657_c002` (Database) | `simplewiki_39657_c002` (Database) | #1 `simplewiki_39657_c002` (Database); #2 `simplewiki_39657_c001` (Database) |

---

## 3. Приклади фінальних відповідей RAG-системи (6 запитів)

Запуск `python -m src.cli --demo --output data/processed/lab4_demo_outputs.json` (модель `qwen2.5:3b`):

| № | Запит | Фінальна відповідь | Цитати | Контракт / час |
|---|---|---|---|---|
| 1 | How does TCP make sure network packets arrive in the right order? | [TCP makes sure network packets arrive in the right order by using a sequence number in the header of each packet. When a sender sends multiple packets, it assigns a sequence number to each packet. The receiver uses t... | `simplewiki_151618_c000` | `answered` (retry=0, 28.1 с) |
| 2 | What is the Pentium F00F bug and how can an unprivileged user crash the processor? | [simplewiki_321105_c000] The Pentium F00F bug is a hardware bug that allows a malicious program running as an unprivileged user to crash the computer by running the instructions (in hexadecimal) F00FC7C8. In assembly... | `simplewiki_321105_c000` | `answered` (retry=0, 21.6 с) |
| 3 | Inside a compiler, what does a lexical analyzer produce and what does the parser build? | Inside a compiler, a lexical analyzer produces a list of tokens. The parser builds an Abstract Syntax Tree (AST). [simplewiki_3742_c001] [simplewiki_3742_c002] | `simplewiki_3742_c001`, `simplewiki_3742_c002` | `answered` (retry=0, 22.9 с) |
| 4 | What three guarantees are described by Eric Brewer's CAP theorem for distributed databases? | [simplewiki_39657_c002] The three guarantees described by Eric Brewer's CAP theorem for distributed databases are Consistency, Availability, and Partition tolerance. | `simplewiki_39657_c002` | `answered` (retry=0, 22.5 с) |
| 5 | What system acts like the Internet's telephone book to turn a website host name into an IP address? | The Domain Name System (DNS) acts like the Internet's telephone book to turn a website host name into an IP address. [simplewiki_164363_c000] | `simplewiki_164363_c000` | `answered` (retry=0, 18.0 с) |
| 6 | What are the ingredients and cooking steps for traditional Ukrainian borscht? | Insufficient context: the provided corpus chunks do not contain information to answer this question. | немає (відмова) | `refusal` (retry=0, 22.3 с) |

---

## 4. Спостережені сильні та слабкі сторони

### Сильні сторони
- гібридний пошук RRF досяг **100.0% Recall@5** (20/20) і `MRR@10 = 0.9042` за ~40 мс;
- локальна модель `qwen2.5:3b` стабільно цитує точні `[chunk_id]` та коректно відмовляється відповідати на запитання поза корпусом (кейс про український борщ);
- валідатор контракту перехоплює навіть спотворені ідентифікатори (наприклад, `[Pentium_187863_c000]`) і захищає вихід повторною спробою або безпечним fallback;
- 100% безкоштовний і повністю локальний стек без API-ключів; усі 12 автотестів проєкту (`unittest`) проходять за ~0.12 с.

### Слабкі сторони
- генерація на CPU займає ~18–30 с на запит через обробку ~1 500–1 900 токенів контексту п'яти чанків;
- індекс BM25 будується в оперативній пам'яті при кожному запуску CLI (~0.4 с);
- поточний контракт перевіряє наявність і належність `chunk_id`, але ще не верифікує семантичну відповідність тексту та не містить захисту від ін'єкцій промпта (буде реалізовано й перевірено в ЛБ-5).
