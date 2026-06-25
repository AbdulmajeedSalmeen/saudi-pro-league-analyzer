from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager
import pandas as pd
import re
import time

TEAMS = {
    "Al Hilal":   "https://www.spl.com.sa/en/teams/3095/al-hilal/overview",
    "Al Nassr":   "https://www.spl.com.sa/en/teams/3093/al-nassr/overview",
    "Al Ittihad": "https://www.spl.com.sa/en/teams/3082/al-ittihad/overview",
    "Al Ahli":    "https://www.spl.com.sa/en/teams/3097/al-ahli/overview",
    "Al Qadsiah": "https://www.spl.com.sa/en/teams/3103/al-qadsiah/overview",
    "Al Ettifaq": "https://www.spl.com.sa/en/teams/3081/al-ettifaq/overview",
    "Al Shabab":  "https://www.spl.com.sa/en/teams/3084/al-shabab/overview",
    "Al Fateh":   "https://www.spl.com.sa/en/teams/3080/al-fateh/overview",
    "Al Taawoun": "https://www.spl.com.sa/en/teams/3089/al-taawoun/overview",
    "Al Fayha":   "https://www.spl.com.sa/en/teams/3086/al-fayha/overview",
    "Al Khaleej": "https://www.spl.com.sa/en/teams/3088/al-khaleej/overview",
    "Al Okhdood": "https://www.spl.com.sa/en/teams/3083/al-okhdood/overview",
    "Damac":      "https://www.spl.com.sa/en/teams/3085/damac/overview",
    "Al Riyadh":  "https://www.spl.com.sa/en/teams/3090/al-riyadh/overview",
    "Neom S.C.":  "https://www.spl.com.sa/en/teams/3113/neom/overview",
    "Al Hazem":   "https://www.spl.com.sa/en/teams/3087/al-hazem/overview",
    "Al Najmah":  "https://www.spl.com.sa/en/teams/3112/al-najmah/overview",
    "Al Kholood": "https://www.spl.com.sa/en/teams/3111/al-kholood/overview",
}

def parse_page(text, team_name):
    """Parse the body text of an SPL team page."""
    d = {
        "team":              team_name,
        "top_scorer_goals":  0,
        "total_goals_season": 0,
        "top_assister":      0,
        "top_appearances":   0,
        "top_saves":         0,
        "squad_depth":       0,
    }

    # ── 1. Goals for season from league table ─────────────────
    # Pattern: "AL HILAL\n34 25 9 0 85 27 +58 84"
    #                              ^^ GF is the 5th number
    team_key = team_name.upper().replace(".", "").replace(" S C", "")
    lg = re.search(
        rf'{re.escape(team_key)}\s+\d+\s+\d+\s+\d+\s+\d+\s+(\d+)',
        text.upper()
    )
    if lg:
        d["total_goals_season"] = int(lg.group(1))

    # ── 2. Top scorer goals ───────────────────────────────────
    # Format in text: "GOALS\n1\n[First]\n[Last]\nGoals\n13"
    gs = re.search(r'GOALS\s+1\s+\S+\s+\S+\s+Goals\s+(\d+)', text)
    if gs:
        d["top_scorer_goals"] = int(gs.group(1))
    else:
        # Fallback: find the first number after "GOALS" section
        gs2 = re.search(r'GOALS\s+\d\s+[\w\s]+\s+(\d+)\s+Shots', text)
        if gs2:
            d["top_scorer_goals"] = int(gs2.group(1))

    # ── 3. Top assister ──────────────────────────────────────
    # Format: "ASSISTS\n1\n[Name]\nAssists\n10"
    ast = re.search(r'ASSISTS\s+1\s+\S+\s+Assists\s+(\d+)', text)
    if ast:
        d["top_assister"] = int(ast.group(1))
    else:
        ast2 = re.search(r'ASSISTS\s+[\w\s]+\s+(\d+)\s+Big Chances', text)
        if ast2:
            d["top_assister"] = int(ast2.group(1))

    # ── 4. Top appearances (most-used player) ────────────────
    # Format: "APPEARANCES\n[First]\n[Last]\n33"
    app = re.search(r'APPEARANCES\s+\S+\s+\S+\s+(\d+)', text)
    if app:
        d["top_appearances"] = int(app.group(1))

    # ── 5. Goalkeeper saves ──────────────────────────────────
    sav = re.search(r'SAVES\s+\S+\s+\S+\s+(\d+)', text)
    if sav:
        d["top_saves"] = int(sav.group(1))

    # ── 6. Squad depth — count unique player names in stats ──
    # Players appear in table rows as: "Name\nClub\nNumber"
    # Collect all names from goals + assists tables
    # Pattern: lines that appear between "# PLAYER TOTAL" and "VIEW FULL TABLE"
    players = set()
    # Find all player table sections
    sections = re.findall(
        r'# PLAYER TOTAL\n(.*?)VIEW FULL TABLE',
        text, re.DOTALL
    )
    for section in sections:
        lines = [l.strip() for l in section.strip().split('\n') if l.strip()]
        # Every 3rd line pattern after rank: rank, name, club, score
        i = 0
        while i < len(lines):
            # Skip rank numbers
            if lines[i].isdigit():
                i += 1
                if i < len(lines) and not lines[i].isdigit():
                    players.add(lines[i])  # player name
            i += 1

    d["squad_depth"] = max(len(players), 15)

    return d


# ── Selenium setup ────────────────────────────────────────────
driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()))
driver.set_window_size(1400, 900)

# Accept cookies
print("Loading site...")
driver.get(list(TEAMS.values())[0])
time.sleep(4)
for btn in driver.find_elements(By.TAG_NAME, "button"):
    if "accept" in btn.text.lower():
        btn.click()
        print("✅ Cookies accepted")
        time.sleep(1)
        break

results = []

for team, url in TEAMS.items():
    print(f"\nScraping {team}...")
    driver.get(url)
    time.sleep(5)

    body_text = driver.find_element(By.TAG_NAME, "body").text
    data = parse_page(body_text, team)
    results.append(data)

    print(f"  ✅ top_goals={data['top_scorer_goals']}  "
          f"gf={data['total_goals_season']}  "
          f"assists={data['top_assister']}  "
          f"appearances={data['top_appearances']}  "
          f"saves={data['top_saves']}  "
          f"squad={data['squad_depth']}")

driver.quit()

df = pd.DataFrame(results)
print("\n=== FINAL RESULTS ===")
print(df.to_string())
df.to_csv("data/spl_scraped_raw.csv", index=False)
print("\nSaved to data/spl_scraped_raw.csv")