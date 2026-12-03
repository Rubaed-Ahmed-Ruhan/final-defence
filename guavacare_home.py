"""Bilingual scanner instructions and research context, independent of screening results."""

import streamlit as st

from ui_content import tr


def show_how_it_works(lang: str, mode: str, model_ids: list[str]) -> None:
    def local(bn: str, en: str) -> str:
        return en if lang == "en" else bn

    steps = [
        ("📷", local("ছবি তুলুন", "Upload a Photo"),
         local("পেয়ারা ফলের একটি পরিষ্কার ছবি তুলে বা বেছে নিয়ে আপলোড করুন।",
               "Take or upload a clear photo of the guava fruit.")),
        ("🔍", local("AI পরীক্ষা", "AI Screening"),
         local("AI মডেলগুলো ফলের ছবি বিশ্লেষণ করে।", "The AI models analyze your photo.")),
        ("📋", local("ফলাফল দেখুন", "View Results"),
         local("প্রাথমিক পরীক্ষার ফলাফল ও পরবর্তী করণীয় দেখুন।",
               "See your preliminary screening result and guidance.")),
    ]
    numbers = "১২৩" if lang == "bn" else "123"
    cards = "".join(
        f'<li><div class="gc-step-mark" aria-hidden="true"><span>{number}</span>{icon}</div>'
        f'<h3>{title}</h3><p>{description}</p></li>'
        for number, (icon, title, description) in zip(numbers, steps)
    )
    about = local("গবেষণা সম্পর্কে", "About the research")
    context = local(
        "পরীক্ষাগারে আলো ও পটভূমি নিয়ন্ত্রণ করা যায়। মাঠে ছায়া, অন্য ফল, পাতার আড়াল ও ক্যামেরার কোণের কারণে একই দাগ ছবিতে ভিন্ন দেখাতে পারে।",
        "Laboratory photos can use even lighting and a plain background. In the field, shadows, nearby fruit, leaves and camera angles can change how the same mark appears.",
    )
    pair = " + ".join(model_ids)
    models = local(
        f"{tr(lang, mode)}-এ {pair} একই ছবি পরীক্ষা করে। দুটি মডেলই Diseased দেখালে পরীক্ষামূলক ধরন-স্কোর গবেষণার বিস্তারিত অংশে পাওয়া যায়।",
        f"In {tr(lang, mode)}, {pair} screen the same photo. After two Diseased votes, experimental subtype scores are available in Research Details.",
    )
    if mode == "unified_anomaly_screening":
        models = tr(lang, "unified_help")
    limits = local(
        "এগুলো গবেষণামূলক মডেল। অজানা রোগ শনাক্ত করার ক্ষমতা যাচাই করা হয়নি। রোগ নিশ্চিত করতে বিশেষজ্ঞের পরীক্ষা প্রয়োজন।",
        "These models are research prototypes. Their ability to detect unknown diseases has not been validated. Confirming the cause requires an expert examination.",
    )
    st.html(f"""
        <section class="gc-notes" lang="{lang}">
          <h2>{local("GuavaCare AI কীভাবে কাজ করে", "How GuavaCare AI Works")}</h2>
          <ol class="gc-steps" role="list">{cards}</ol>
          <details><summary>{about}</summary><h3>{tr(lang, "research_title")}</h3>
            <p>{tr(lang, "university")}</p>
            <p>{context}</p><p>{models}</p><p>{limits}</p></details>
        </section>
    """)
