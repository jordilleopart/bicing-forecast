"""Calendar information and feature engineering (features arrive in Phase 4)."""

from datetime import date

# Barcelona city public holidays in 2026, including the two local ones.
# Source: https://ajuntament.barcelona.cat/calendarifestius/en
HOLIDAYS = frozenset(
    date(2026, month, day)
    for month, day in [(1, 1), (1, 6), (4, 3), (4, 6), (5, 1), (5, 25), (6, 24),
                       (8, 15), (9, 11), (9, 24), (10, 12), (12, 8), (12, 25), (12, 26)]
)
