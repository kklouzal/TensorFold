"""Frozen short-prompt corpus shared by the campaign and Gemma decode evaluations."""

PROMPTS = (
    "Write a thread-safe LRU cache in Python with unit tests.",
    "Explain how a sliding-window rate limiter works and when to prefer a token bucket.",
    "Compute the expected queue length of an M/M/4 queue at 500 requests/s with 3 ms mean service time.",
    "Write a shell pipeline that lists the five largest files in a folder as a Markdown table.",
    "Summarize the causes of the 2008 financial crisis in five bullet points.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Write a Go HTTP handler that streams server-sent events and explain its error handling.",
    "Explain the CAP theorem with a concrete example for each trade-off.",
    "Translate this to French and explain two idioms: 'It is raining cats and dogs; break a leg.'",
    "Write a SQL query that finds the top three customers by revenue per month, with window functions.",
    "Describe how photosynthesis works to a ten-year-old.",
    "Review this Python for bugs: def avg(xs): return sum(xs) / len(xs) if xs else 0 / 0",
)
