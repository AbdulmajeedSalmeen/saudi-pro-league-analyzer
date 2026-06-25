"""
Expected runtime: ~20-30 minutes for all 270 team-season combinations.

"""

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager
import time, re, csv, os

TEAMS = {
    "Al Hilal":   ("3095", "al-hilal"),
    "Al Nassr":   ("3093", "al-nassr"),
    "Al Ittihad": ("3082", "al-ittihad"),
    "Al Ahli":    ("3097", "al-ahli"),
    "Al Qadsiah": ("3103", "al-qadsiah"),
    "Al Ettifaq": ("3081", "al-ettifaq"),
    "Al Shabab":  ("3084", "al-shabab"),
    "Al Fateh":   ("3080", "al-fateh"),
    "Al Taawoun": ("3089", "al-taawoun"),
    "Al Fayha":   ("3086", "al-fayha"),
    "Al Khaleej": ("3088", "al-khaleej"),
    "Al Okhdood": ("3083", "al-okhdood"),
    "Damac":      ("3085", "damac"),
    "Al Riyadh":  ("3090", "al-riyadh"),
    "Neom S.C.":  ("3113", "neom"),
    "Al Hazem":   ("3087", "al-hazem"),
    "Al Najmah":  ("3112", "al-najmah"),
    "Al Kholood": ("3111", "al-kholood"),
}

SEASONS = {
    "859": "2025/26", "858": "2024/25", "843": "2023/24", "844": "2022/23",
    "857": "2021/22", "856": "2020/21", "854": "2019/20", "853": "2018/19",
    "852": "2017/18", "851": "2016/17", "850": "2015/16", "848": "2014/15",
    "847": "2013/14", "846": "2012/13", "845": "2011/12",
}

# v2: leading \n anchor prevents matching mid-token digits; age group is
# now optional so a missing age doesn't swallow/skip the whole player.
PLAYER_RE = re.compile(
    r'\n(\d{1,3})\n(.+?)\nAGE\n(?:(\d{1,2})\n)?POSITION\n(\w+)\nCOUNTRY\n([A-Z]{2,3})',
    re.DOTALL
)
MANAGER_RE = re.compile(
    r'MANAGER\s*/\s*COACH\n(.+?)\nAGE\n(?:(\d{1,2})\n)?POSITION\n(\w+)\nCOUNTRY\n([A-Z]{2,3})',
    re.DOTALL
)
PLAYER_LINK_RE = re.compile(r'/players/(\d+)/([\w-]+)')

OUT_PATH = "data/squad_history.csv"
os.makedirs("data", exist_ok=True)

# Resume support
done_pairs = set()
if os.path.exists(OUT_PATH):
    with open(OUT_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done_pairs.add((row["team"], row["season"]))
    print(f"Resuming -- {len(done_pairs)} team-season pairs already scraped, will skip those.\n")

write_header = not os.path.exists(OUT_PATH)
out_file = open(OUT_PATH, "a", newline="", encoding="utf-8")
writer = csv.writer(out_file)
if write_header:
    writer.writerow(["team", "season", "season_id", "player_id", "player_slug",
                      "player_name", "shirt_number", "age", "position", "nationality"])
    out_file.flush()

driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()))
driver.set_window_size(1400, 900)

print("Loading site and accepting cookies...")
driver.get("https://www.spl.com.sa/en/teams/3082/al-ittihad/squad?compSeason=859")
time.sleep(4)
for btn in driver.find_elements(By.TAG_NAME, "button"):
    if "accept" in btn.text.lower():
        btn.click()
        print("Cookies accepted\n")
        time.sleep(1)
        break

total_rows = 0
empty_team_seasons = []
pair_count = 0
total_pairs = len(TEAMS) * len(SEASONS)

for team_name, (team_id, slug) in TEAMS.items():
    for season_id, season_label in SEASONS.items():
        pair_count += 1
        if (team_name, season_label) in done_pairs:
            continue

        url = f"https://www.spl.com.sa/en/teams/{team_id}/{slug}/squad?compSeason={season_id}"
        try:
            driver.get(url)
            time.sleep(3)
        except Exception as e:
            print(f"  [FAIL {pair_count}/{total_pairs}] {team_name} {season_label}: page load failed ({e})")
            continue

        body_text = "\n" + driver.find_element(By.TAG_NAME, "body").text

        links = driver.find_elements(By.TAG_NAME, "a")
        player_link_info = []
        for l in links:
            href = l.get_attribute("href") or ""
            m = PLAYER_LINK_RE.search(href)
            if m:
                player_link_info.append((m.group(1), m.group(2)))

        players = PLAYER_RE.findall(body_text)
        manager = MANAGER_RE.findall(body_text)

        if not players:
            empty_team_seasons.append((team_name, season_label))
            print(f"  [EMPTY {pair_count}/{total_pairs}] {team_name} {season_label}: 0 players found (likely not in SPL that season)")
            continue

        rows_this_page = []
        for i, (shirt, name_block, age, position, country) in enumerate(players):
            name = " ".join(name_block.split())
            pid, pslug = player_link_info[i] if i < len(player_link_info) else ("", "")
            rows_this_page.append([team_name, season_label, season_id, pid, pslug, name,
                                    shirt, age, position, country])

        for name_block, age, position, country in manager:
            name = " ".join(name_block.split())
            idx = len(players)
            pid, pslug = player_link_info[idx] if idx < len(player_link_info) else ("", "")
            rows_this_page.append([team_name, season_label, season_id, pid, pslug, name,
                                    "", age, position, country])

        expected = len(player_link_info)
        got = len(rows_this_page)
        mismatch_flag = " *** COUNT MISMATCH ***" if abs(expected - got) > 0 else ""

        for row in rows_this_page:
            writer.writerow(row)
        out_file.flush()
        total_rows += len(rows_this_page)

        print(f"  [OK {pair_count}/{total_pairs}] {team_name} {season_label}: "
              f"{len(players)} players" + (" + manager" if manager else "")
              + f" (links found: {expected}){mismatch_flag}")

out_file.close()
driver.quit()

print(f"\n{'='*55}")
print(f"DONE -- {total_rows} total rows written to {OUT_PATH}")
print(f"Empty team-seasons (team likely not in SPL that year): {len(empty_team_seasons)}")
for tm, sn in empty_team_seasons:
    print(f"  {tm} -- {sn}")
print(f"{'='*55}")
print(f"THE END")