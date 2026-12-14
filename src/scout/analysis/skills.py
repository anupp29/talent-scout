"""Skill variant merging, per-posting counting, and category tagging."""

from __future__ import annotations

from collections import Counter
from statistics import median
from typing import Literal

from scout.schemas.brief import SkillStat
from scout.schemas.llm import Extraction

SkillCategory = Literal["technical", "tool", "domain", "soft"]

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "sql server": "SQL Server",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "tsql": "T-SQL",
    "t-sql": "T-SQL",
    "sql": "SQL",
    "py": "Python",
    "python": "Python",
    "python 3": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms power bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "amazon web services": "AWS",
    "aws": "AWS",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "google cloud platform": "Google Cloud",
    "ms azure": "Azure",
    "microsoft azure": "Azure",
    "azure": "Azure",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
    "airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "llm": "LLMs",
    "llms": "LLMs",
    "genai": "Generative AI",
    "gen ai": "Generative AI",
    "generative ai": "Generative AI",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "etl": "ETL",
    "elt": "ELT",
    "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "data modeling": "Data Modeling",
    "data modelling": "Data Modeling",
    "communication": "Communication",
    "stakeholder management": "Stakeholder Management",
    "problem solving": "Problem Solving",
    "problem-solving": "Problem Solving",
    "leadership": "Leadership",
    "agile": "Agile",
    "git": "Git",
    "github": "GitHub",
    "jira": "Jira",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "go": "Go",
    "golang": "Go",
    "r": "R",
    "sas": "SAS",
    "sap": "SAP",
    "salesforce": "Salesforce",
    "autocad": "AutoCAD",
    "solidworks": "SolidWorks",
}

SKILL_CATEGORIES: dict[str, SkillCategory] = {
    "Python": "technical",
    "SQL": "technical",
    "R": "technical",
    "Java": "technical",
    "JavaScript": "technical",
    "TypeScript": "technical",
    "C++": "technical",
    "C#": "technical",
    "Go": "technical",
    "PostgreSQL": "tool",
    "MySQL": "tool",
    "SQL Server": "tool",
    "T-SQL": "technical",
    "Excel": "tool",
    "Power BI": "tool",
    "Tableau": "tool",
    "Looker": "tool",
    "Snowflake": "tool",
    "BigQuery": "tool",
    "Amazon Redshift": "tool",
    "dbt": "tool",
    "Apache Airflow": "tool",
    "Apache Spark": "tool",
    "PySpark": "technical",
    "AWS": "tool",
    "Azure": "tool",
    "Google Cloud": "tool",
    "Docker": "tool",
    "Kubernetes": "tool",
    "Git": "tool",
    "GitHub": "tool",
    "Jira": "tool",
    "SAP": "tool",
    "Salesforce": "tool",
    "SAS": "tool",
    "AutoCAD": "tool",
    "SolidWorks": "tool",
    "React": "technical",
    "Node.js": "technical",
    "REST APIs": "technical",
    "CI/CD": "technical",
    "scikit-learn": "tool",
    "TensorFlow": "tool",
    "PyTorch": "tool",
    "Machine Learning": "domain",
    "Deep Learning": "domain",
    "NLP": "domain",
    "LLMs": "domain",
    "Generative AI": "domain",
    "ETL": "domain",
    "ELT": "domain",
    "Data Visualization": "domain",
    "A/B Testing": "domain",
    "Statistics": "domain",
    "Data Modeling": "domain",
    "Agile": "domain",
    "Communication": "soft",
    "Stakeholder Management": "soft",
    "Problem Solving": "soft",
    "Leadership": "soft",
}


def canonicalise_skill(raw: str) -> str:
    cleaned = " ".join((raw or "").strip().split())
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low in SKILL_ALIASES:
        return SKILL_ALIASES[low]
    # Keep uppercase acronyms like BI, SQL, API, AWS, CRM intact
    if cleaned.isupper() and len(cleaned) <= 6:
        return cleaned
    return cleaned.title() if cleaned.islower() else cleaned


def infer_skill_category(canonical: str) -> SkillCategory:
    if canonical in SKILL_CATEGORIES:
        return SKILL_CATEGORIES[canonical]
    low = canonical.lower()
    if any(k in low for k in ("communication", "leadership", "team", "stakeholder", "collaboration", "presentation")):
        return "soft"
    if any(k in low for k in ("bi", "excel", "tableau", "aws", "azure", "gcp", "docker", "sql", "oracle", "sap", "jira")):
        return "tool"
    if any(k in low for k in ("analytics", "modeling", "modelling", "forecasting", "testing", "etl", "finance", "marketing")):
        return "domain"
    return "technical"


def compute_skill_stats(
    relevant_extractions: list[Extraction],
    top_n: int = 12,
) -> tuple[list[SkillStat], float, float]:
    """Count each canonical skill at most once per relevant posting.

    Returns (top_skills, median_skills_per_posting, senior_share).
    """
    n = len(relevant_extractions)
    if n == 0:
        return [], 0.0, 0.0

    counts: Counter[str] = Counter()
    per_posting_lengths: list[int] = []
    senior_count = 0

    for ext in relevant_extractions:
        unique_skills = {canonicalise_skill(s) for s in ext.skills if canonicalise_skill(s)}
        for skill in unique_skills:
            counts[skill] += 1
        per_posting_lengths.append(len(unique_skills))
        if ext.seniority in ("senior", "lead"):
            senior_count += 1

    # Rank by count desc, preferring technical/tool before domain/soft on exact ties
    cat_priority = {"technical": 0, "tool": 1, "domain": 2, "soft": 3}
    ranked = sorted(
        counts.items(),
        key=lambda item: (-item[1], cat_priority[infer_skill_category(item[0])], item[0]),
    )[:top_n]

    stats = [
        SkillStat(
            name=name,
            category=infer_skill_category(name),
            count=cnt,
            share=round(cnt / n, 4),
        )
        for name, cnt in ranked
    ]
    med_skills = round(float(median(per_posting_lengths)), 2) if per_posting_lengths else 0.0
    senior_share = round(senior_count / n, 4)
    return stats, med_skills, senior_share
