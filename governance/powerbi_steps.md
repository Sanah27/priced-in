# Quality dashboard in Power BI Desktop

One report page built from two files:
- `quality_scorecard.csv`: one row per data-quality check, written by `quality_checks.py`;
- `issue_log.csv`: one row per issue.

Before you start, refresh the scorecard from the project root:

```bash
python governance/quality_checks.py
```

## Quick start: open the ready-made project

[`powerbi/QualityDashboard.pbip`](powerbi/QualityDashboard.pbip) is a Power BI Project (text files) that already has both tables, the measures below and the finished page.

1. Open **Power BI Desktop** (a 2024 or later version), then **File → Open** and pick `governance\powerbi\QualityDashboard.pbip`.
   - If it says the report format is not supported, turn on **File → Options and settings → Options → Preview features → Power BI Project (.pbip) save option** and **Store reports using enhanced metadata format (PBIR)**, restart, and open it again.
2. **Set the data folder before refreshing.** The CSV folder is a parameter, `ProjectFolder`, which ships as the placeholder `C:\path\to\priced-in`. Go to **Home → Transform data → Edit parameters** and set it to your clone's root folder, the one that contains `governance\`, with no trailing backslash.
3. Click **Home → Refresh**. A "could not find file" error means `ProjectFolder` is still wrong.
4. **File → Save as** `governance\quality_dashboard.pbix` if you also want a single-file copy. Then take the screenshot (section 4).

This project was written by hand, not saved from Power BI, and has not been opened in Power BI Desktop yet. If something fails to load, the error message names the file. Sections 1–3 build the same page from scratch.

## 1. Load the two files

1. **Home → Get data → Text/CSV**, then pick `governance\quality_scorecard.csv`.
2. In the preview, check **File origin** is **65001: Unicode (UTF-8)** and **Delimiter** is **Comma**. Click **Transform Data**.
3. Rename the query to `Scorecard` (Query Settings → Name).
4. Set each column's type with the type icon in its header:

   | Column | Type |
   |---|---|
   | dataset, check, dimension, status, issue_id | Text |
   | rows_tested, rows_passed, rows_failed | Whole Number |
   | pass_rate | Decimal Number |
   | run_date | Date |

   If `pass_rate` or `run_date` show errors, your Windows region may use a comma for decimals or a different date order. Use the type icon → **Using Locale…** → **English (United States)** instead.
5. **Home → New Source → Text/CSV**, then pick `governance\issue_log.csv`. Click **OK**, then rename the query `Issues`.
6. Set `date_recorded` to **Date**, with the same locale tip if needed, and every other column to **Text**.
7. **Home → Close & Apply.**

No relationship between the two tables is needed.

## 2. Measures

Select the `Scorecard` table in the **Data** pane, then **Modeling → New measure**. Create each measure below, pasting each one exactly as written.

```DAX
Checks = COUNTROWS ( Scorecard )
```

```DAX
Overall pass rate = AVERAGE ( Scorecard[pass_rate] )
```

```DAX
Checks with failing rows = CALCULATE ( [Checks], Scorecard[rows_failed] > 0 )
```

Then select the `Issues` table and create:

```DAX
Issue count = COUNTROWS ( Issues )
```

The measure can't be called `Issues`, because Power BI doesn't let a measure share a table's name.

Format the rates as percentages:
- Click **Overall pass rate**, then **Measure tools → Format: Percentage**, with 1 decimal place.
- Click the **pass_rate** column, then **Column tools → Format: Percentage**.

*Overall pass rate* is the average of the checks' pass rates, so each check counts once. The date-only timestamp check (I-10) passes only 0.27% of rows, so it pulls the average down; that is intended. For a rate weighted by row counts instead, add:

```DAX
Row pass rate = DIVIDE ( SUM ( Scorecard[rows_passed] ), SUM ( Scorecard[rows_tested] ) )
```

## 3. Build the page

1. **Card, overall pass rate.** Visualizations → **Card**. Drag **Overall pass rate** to *Fields*.
2. **Card, number of checks.** Add another **Card** and drag **Checks** to *Fields*.
3. **Bar chart, pass rate by dimension.** Add a **Clustered bar chart**.
   - *Y-axis*: `Scorecard[dimension]`. *X-axis*: **Overall pass rate**.
   - Format → **Data labels: On**.
   - Click the "…" on the visual → **Sort axis → Overall pass rate**, ascending.
4. **Table, failed checks.** Add a **Table** with these fields, in order: `dataset`, `check`, `dimension`, `rows_tested`, `rows_failed`, `pass_rate`, `status`, `issue_id`.
   - In the **Filters** pane, under *Filters on this visual*, set **rows_failed** to *Advanced filtering → is greater than → 0 → Apply filter*.
   - Title it *Checks with failing rows*. A status of KNOWN means the failure is explained in the issue log (`issue_id`). FAIL means something is unexpected.
5. **Slicer, dataset.** Add a **Slicer** and drag `Scorecard[dataset]` to *Field*.
   - Format → Slicer settings → **Style: Tile** or **Dropdown**.
   - It filters the two cards, the bar chart and the table. It does not filter the donut, because the issue log has no dataset column.
6. **Donut, issues by status.** Add a **Donut chart**.
   - *Legend*: `Issues[status]`. *Values*: **Issue count**.
   - Format → Detail labels → **Label contents: Category, data value**.
   - Optionally drag `Issues[id]` and `Issues[issue]` to *Tooltips*.

Suggested layout: the two cards and the slicer across the top, the bar chart and donut in the middle, and the table along the bottom.

## 4. Save, screenshot, refresh

1. **File → Save as** `governance\quality_dashboard.pbix`.
2. Power BI Desktop has no image export. Take a screenshot of the page instead (**Win + Shift + S**) and save it as `governance\quality_dashboard.png`. The README shows it from there.
3. After the data changes, run `python governance/quality_checks.py` again, then **Home → Refresh** in Power BI.

**Before committing the .pbix:**
- It stores the full path of the CSV files, which includes your Windows user folder name (*Transform data → Data source settings* shows it).
- It also holds a copy of the two CSVs. Both are public anyway; they contain no article text or keys.
