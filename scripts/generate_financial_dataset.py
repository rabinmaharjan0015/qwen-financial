"""Generate a 3,000+ row Qwen3 financial tool-calling and Q&A dataset."""

from __future__ import annotations

import json
import random
from pathlib import Path

SYSTEM_PROMPT = (
    "You are Qwen3 Financial Analyst, an AI assistant specialized in NEPSE, Wall Street, "
    "global equities, and real estate. Always use your live internet tools when asked for "
    "current prices, dividends, market status, or recent news."
)

NEPSE_STOCKS = [
    ("NABIL", "Nabil Bank Limited", "Commercial Bank"),
    ("NICA", "NIC Asia Bank", "Commercial Bank"),
    ("SCB", "Standard Chartered Bank Nepal", "Commercial Bank"),
    ("EBL", "Everest Bank Limited", "Commercial Bank"),
    ("GBIME", "Global IME Bank", "Commercial Bank"),
    ("HBL", "Himalayan Bank Limited", "Commercial Bank"),
    ("PRVU", "Prabhu Bank Limited", "Commercial Bank"),
    ("SBL", "Siddhartha Bank Limited", "Commercial Bank"),
    ("SANIMA", "Sanima Bank Limited", "Commercial Bank"),
    ("NMB", "NMB Bank Limited", "Commercial Bank"),
    ("NTC", "Nepal Telecom", "Telecom"),
    ("HIDCL", "Hydroelectricity Investment and Development Co.", "Investment"),
    ("UPPER", "Upper Tamakoshi Hydropower", "Hydropower"),
    ("CHCL", "Chilime Hydropower Company", "Hydropower"),
    ("API", "Api Power Company", "Hydropower"),
    ("SHPC", "Sanima Mai Hydropower", "Hydropower"),
    ("AKPL", "Arun Kabeli Power", "Hydropower"),
    ("NHPC", "National Hydro Power Company", "Hydropower"),
    ("SHIVM", "Shivam Cements", "Manufacturing"),
    ("UNL", "Unilever Nepal Limited", "Manufacturing"),
    ("HDL", "Himalayan Distillery", "Manufacturing"),
    ("CIT", "Citizen Investment Trust", "Investment"),
    ("NIFRA", "Nepal Infrastructure Bank", "Infrastructure"),
    ("NLIC", "Nepal Life Insurance", "Life Insurance"),
    ("LICN", "Life Insurance Corporation Nepal", "Life Insurance"),
    ("SICL", "Shikhar Insurance", "Non-Life Insurance"),
    ("CBBL", "Chhimek Laghubitta", "Microfinance"),
    ("DDBL", "Deprosc Laghubitta", "Microfinance"),
    ("NUBL", "Nirdhan Utthan Laghubitta", "Microfinance"),
    ("MNBBL", "Muktinath Bikas Bank", "Development Bank"),
    ("GBBL", "Garima Bikas Bank", "Development Bank"),
    ("SHL", "Soaltee Hotel", "Hotels"),
    ("TRH", "Taragaon Regency Hotel", "Hotels"),
]

WALL_STREET_STOCKS = [
    ("AAPL", "Apple Inc."),
    ("NVDA", "NVIDIA Corporation"),
    ("MSFT", "Microsoft Corporation"),
    ("AMZN", "Amazon.com Inc."),
    ("GOOGL", "Alphabet Inc."),
    ("META", "Meta Platforms Inc."),
    ("TSLA", "Tesla Inc."),
    ("BRK-B", "Berkshire Hathaway"),
    ("JPM", "JPMorgan Chase"),
    ("V", "Visa Inc."),
    ("JNJ", "Johnson & Johnson"),
    ("WMT", "Walmart Inc."),
    ("PG", "Procter & Gamble"),
    ("XOM", "Exxon Mobil"),
    ("AMD", "Advanced Micro Devices"),
    ("NFLX", "Netflix Inc."),
    ("AVGO", "Broadcom Inc."),
    ("COST", "Costco Wholesale"),
    ("SPY", "SPDR S&P 500 ETF"),
    ("QQQ", "Invesco QQQ Trust"),
    ("^GSPC", "S&P 500 Index"),
    ("^IXIC", "NASDAQ Composite"),
    ("^DJI", "Dow Jones Industrial Average"),
]

REITS_AND_REGIONS = [
    ("VNQ", "Vanguard Real Estate ETF", True),
    ("O", "Realty Income Corporation", True),
    ("PLD", "Prologis Inc.", True),
    ("AMT", "American Tower Corporation", True),
    ("XLRE", "Real Estate Select Sector SPDR", True),
    ("SPG", "Simon Property Group", True),
    ("Kathmandu Nepal", "Kathmandu Valley", False),
    ("Lalitpur Nepal", "Lalitpur", False),
    ("Pokhara Nepal", "Pokhara", False),
    ("US housing market", "United States", False),
    ("Dubai real estate", "Dubai", False),
    ("London property market", "London", False),
]

NEPSE_TOPICS = [
    ("dividend", "latest NEPSE dividend announcements"),
    ("bonus share", "recent NEPSE bonus share proposals"),
    ("IPO", "upcoming IPOs on MeroShare"),
    ("right share", "current NEPSE right share notices"),
    ("book closure", "upcoming NEPSE book closure dates"),
    ("AGM", "recent NEPSE company AGM notices"),
    ("news", "today's ShareSansar and MeroLagani NEPSE headlines"),
]

CONCEPT_QAS = [
    (
        "What is the difference between cash dividend and bonus share in NEPSE?",
        "In NEPSE, a **cash dividend** distributes profits directly to your bank account (subject to 5% dividend tax), whereas a **bonus share** issues additional shares proportional to your holding, increasing your share count while adjusting the stock price on the book closure date.",
    ),
    (
        "How do I apply for an IPO in Nepal using MeroShare?",
        "To apply for an IPO via **MeroShare**: 1) Log in to `meroshare.cdsc.com.np`, 2) Go to **My ASBA -> Apply for Issue**, 3) Select the open IPO, enter your kitta quantity, bank account, and CRN number, and 4) Confirm with your 4-digit transaction PIN.",
    ),
    (
        "What does Book Closure Date mean for NEPSE dividends?",
        "Only shareholders holding the stock **before** the Book Closure Date (i.e., buying on or before the last trading day prior to book closure) are eligible for the announced dividend, bonus shares, right shares, or AGM participation.",
    ),
    (
        "How should I compare P/E and P/B ratios for NEPSE commercial banks?",
        "For NEPSE banks, **P/E** measures price relative to annual EPS, while **P/B** compares market price to book value per share. Because bank balance sheets consist largely of financial assets, P/B alongside ROE and NPL (Non-Performing Loans) is especially informative.",
    ),
    (
        "What is a REIT and how does it pay investors?",
        "A **REIT (Real Estate Investment Trust)** owns or finances income-producing real estate (apartments, warehouses, data centers, retail) and typically distributes at least 90% of taxable income as dividends. Examples include `VNQ` (broad ETF) and `O` (Realty Income).",
    ),
]


def make_msg(user_text: str, tool_name: str | None, tool_args: dict | None, tool_result: dict | None, final_text: str) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    if tool_name and tool_args is not None and tool_result is not None:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": tool_name, "arguments": json.dumps(tool_args)},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "name": tool_name,
                "content": json.dumps(tool_result),
            }
        )
    messages.append({"role": "assistant", "content": final_text})
    return {"messages": messages}


def build_dataset(target_count: int = 3200, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []

    nepse_templates = [
        "What is the live share price of {sym} on NEPSE?",
        "Check {sym} ({name}) latest trading price and % change in NEPSE.",
        "Curl live ShareSansar data for {sym} right now.",
        "How is {sym} performing in the {sector} sector on NEPSE today?",
        "Give me the current NEPSE quote for {sym}.",
    ]
    ws_templates = [
        "What is {sym} trading at on Wall Street right now?",
        "Check {name} ({sym}) current stock price and P/E ratio.",
        "Give me a live quote for {sym}.",
        "How is {sym} performing today in the US market?",
    ]
    div_templates = [
        "Show me {phrase} from ShareSansar and MeroShare.",
        "Any updates on {topic} for {sym} in NEPSE?",
        "Find {sym} {topic} news on ShareSansar or MeroLagani.",
        "Check NEPSE {topic} announcements right now.",
    ]

    while len(rows) < target_count:
        choice = rng.random()
        if choice < 0.30:
            sym, name, sector = rng.choice(NEPSE_STOCKS)
            ltp = round(rng.uniform(180, 3200), 1)
            chg = round(rng.uniform(-5.5, 9.9), 2)
            prompt = rng.choice(nepse_templates).format(sym=sym, name=name, sector=sector)
            use_open_web = "internet" in prompt.lower() or "curl" in prompt.lower() or rng.random() < 0.35
            if use_open_web:
                rows.append(
                    make_msg(
                        prompt,
                        "search_and_read_web",
                        {"query": f"NEPSE {sym} share price today", "read_top_pages": 2},
                        {"source": "search_and_read_web", "search_results": [{"title": f"{sym} Live Price", "url": f"https://example.com/{sym}"}], "curled_pages": [{"content": f"{sym} ({name}) latest price NPR {ltp} ({chg:+}%)"}]},
                        f"From live web search and page reading, **{sym}** ({name}) is at **NPR {ltp}** ({chg:+}%).",
                    )
                )
            else:
                rows.append(
                    make_msg(
                        prompt,
                        "get_nepse_stock",
                        {"symbol": sym},
                        {"source": "nepse-data-api", "market_status": {"isOpen": "OPEN"}, "stock": {"symbol": sym, "ltp": ltp, "percentageChange": chg}},
                        f"**{sym}** ({name}, {sector}) on NEPSE is trading at **NPR {ltp}** ({chg:+}%).",
                    )
                )
        elif choice < 0.55:
            sym, name = rng.choice(WALL_STREET_STOCKS)
            price = round(rng.uniform(45, 950), 2)
            chg = round(rng.uniform(-4.0, 5.5), 2)
            pe = round(rng.uniform(12.0, 58.0), 1)
            prompt = rng.choice(ws_templates).format(sym=sym, name=name)
            rows.append(
                make_msg(
                    prompt,
                    "get_wall_street_stock",
                    {"symbol": sym},
                    {"source": "yfinance", "symbol": sym, "name": name, "currency": "USD", "price": price, "change_percent": chg, "pe_ratio": pe},
                    f"**{name} ({sym})** is trading at **${price} USD** ({chg:+}%), with a trailing P/E ratio of **{pe}**.",
                )
            )
        elif choice < 0.80:
            topic, phrase = rng.choice(NEPSE_TOPICS)
            sym, name, _ = rng.choice(NEPSE_STOCKS)
            tmpl = rng.choice(div_templates)
            include_sym = "{sym}" in tmpl
            prompt = tmpl.format(phrase=phrase, topic=topic, sym=sym)
            bonus = rng.randint(5, 20)
            cash = round(rng.uniform(2.0, 15.0), 2)
            args = {"topic": topic, "symbol": sym} if include_sym else {"topic": topic}
            rows.append(
                make_msg(
                    prompt,
                    "get_nepse_news_and_dividends",
                    args,
                    {
                        "source": "duckduckgo_web_search",
                        "topic": topic,
                        "results": [{"title": f"{sym} {topic.title()} Update", "snippet": f"{name} announced {bonus}% bonus and {cash}% cash dividend.", "url": "https://www.sharesansar.com"}],
                    },
                    f"Latest **{topic}** update from ShareSansar/MeroShare: **{sym}** ({name}) announced **{bonus}% bonus shares** and **{cash}% cash dividend**.",
                )
            )
        elif choice < 0.92:
            key, label, is_reit = rng.choice(REITS_AND_REGIONS)
            if is_reit:
                price = round(rng.uniform(50, 260), 2)
                prompt = f"How is the real estate REIT {key} ({label}) performing?"
                rows.append(
                    make_msg(
                        prompt,
                        "get_real_estate_market",
                        {"topic_or_reit": key},
                        {"query": key, "reit_quote": {"symbol": key, "price": price}, "web_insights": {"results": [{"title": f"{key} Outlook", "snippet": "REIT yields track Treasury rates."}]}},
                        f"**{label} ({key})** is trading at **${price} USD**, with REIT performance closely tied to Treasury yield movements.",
                    )
                )
            else:
                prompt = f"What are the latest real estate market trends in {label}?"
                rows.append(
                    make_msg(
                        prompt,
                        "get_real_estate_market",
                        {"topic_or_reit": key},
                        {"query": key, "web_insights": {"results": [{"title": f"{label} Property Report", "snippet": "Demand remains steady in prime urban corridors."}]}},
                        f"Recent real estate insights for **{label}** show steady demand in prime urban corridors.",
                    )
                )
        else:
            q, a = rng.choice(CONCEPT_QAS)
            rows.append(make_msg(q, None, None, None, a))

    return rows[:target_count]


if __name__ == "__main__":
    out_path = Path("data/financial_training_3k.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset(target_count=3200)
    with out_path.open("w", encoding="utf-8") as f:
        for row in dataset:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Generated {len(dataset)} training rows at {out_path}")
