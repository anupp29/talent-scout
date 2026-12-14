"""Title frequency ranking and Joveo CSM programmatic-ad campaign signals."""

from __future__ import annotations

from collections import Counter

from scout.analysis.normalise import clean_display_title
from scout.schemas.brief import CSMSignals, Posting, TitleStat


def compute_title_and_csm_signals(
    relevant_postings: list[Posting],
    disclosure_rate: float,
    top_3_employer_share: float,
    within_7d_share: float,
) -> tuple[list[TitleStat], str | None, int, CSMSignals]:
    """Rank normalised titles and derive Joveo CSM campaign readiness takeaways."""
    n = len(relevant_postings)
    if n == 0:
        return (
            [],
            None,
            0,
            CSMSignals(
                title_standardisation_share=0.0,
                title_standardisation_note="No relevant postings available to evaluate title patterns.",
                pay_transparency_note="No postings available to evaluate pay transparency.",
                competition_velocity_note="No postings available to evaluate publisher competition.",
            ),
        )

    title_counts: Counter[str] = Counter()
    for p in relevant_postings:
        cleaned = clean_display_title(p.title)
        if cleaned:
            title_counts[cleaned] += 1

    # Break equal-count ties toward clean, non-compound, concise real titles
    ranked = sorted(
        title_counts.items(),
        key=lambda item: (-item[1], "/" in item[0] or "(" in item[0], len(item[0]), item[0]),
    )[:5]
    top_titles = [TitleStat(title=t, count=c, share=round(c / n, 4)) for t, c in ranked]
    suggested_title = ranked[0][0] if ranked else None
    suggested_count = ranked[0][1] if ranked else 0

    top_3_title_sum = sum(c for _, c in title_counts.most_common(3))
    std_share = round(top_3_title_sum / n, 4)

    if std_share >= 0.45:
        title_note = (
            f"High title clustering ({round(std_share * 100)}% across top 3 titles, led by '{suggested_title}'): "
            "use the standard title verbatim so programmatic job board search taxonomy matches cleanly."
        )
    else:
        title_note = (
            f"Fragmented job titles ({round(std_share * 100)}% across top 3 titles): "
            f"anchor on '{suggested_title}' rather than creative internal titles to maximise click-through on publishers."
        )

    if disclosure_rate < 0.25:
        pay_note = (
            f"Low pay transparency ({round(disclosure_rate * 100)}% disclosed): "
            "publishing a P25-P75 salary band differentiates the ad across boards and improves apply-start conversion."
        )
    elif disclosure_rate >= 0.50:
        pay_note = (
            f"High pay transparency ({round(disclosure_rate * 100)}% disclosed): "
            "candidates expect upfront pay; omitting a salary range risks higher CPA and lower apply completion."
        )
    else:
        pay_note = (
            f"Moderate pay transparency ({round(disclosure_rate * 100)}% disclosed): "
            "including a competitive salary band keeps the campaign competitive against transparent listings."
        )

    if top_3_employer_share >= 0.40:
        comp_note = (
            f"Concentrated publisher competition (top 3 employers hold {round(top_3_employer_share * 100)}% of ads; "
            f"{round(within_7d_share * 100)}% posted in last 7 days): sharpen skills-first JD hooks and monitor CPC bids."
        )
    else:
        comp_note = (
            f"Fragmented employer demand (top 3 employers hold {round(top_3_employer_share * 100)}% of ads; "
            f"{round(within_7d_share * 100)}% posted in last 7 days): broad publisher distribution should perform steadily."
        )

    return (
        top_titles,
        suggested_title,
        suggested_count,
        CSMSignals(
            title_standardisation_share=std_share,
            title_standardisation_note=title_note,
            pay_transparency_note=pay_note,
            competition_velocity_note=comp_note,
        ),
    )
