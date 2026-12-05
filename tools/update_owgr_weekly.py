"""
Update OWGR Rankings - Weekly Update Script

This script:
1. Fetches the latest OWGR PDF for the current week
2. Parses it
3. Adds player IDs
4. Appends to existing rankings
5. Rebuilds features
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from scrapers.parse_owgr_pdfs_v2 import parse_owgr_pdf
from features.player_ids import PlayerRegistry, normalize_name


def get_current_week_year():
    """Get current ISO week and year."""
    now = datetime.now()
    iso_calendar = now.isocalendar()
    return iso_calendar.year, iso_calendar.week


def download_latest_owgr():
    """Download the most recent OWGR PDF if not already present."""
    print("\n" + "="*70)
    print("DOWNLOADING LATEST OWGR PDF")
    print("="*70)
    
    year, week = get_current_week_year()
    print(f"\n📅 Current: Year {year}, Week {week}")
    
    # Check if we already have data for this week
    existing_file = Path('data_files/owgr_rankings.parquet')
    latest_year, latest_week = 0, 0
    if existing_file.exists():
        existing = pd.read_parquet(existing_file)
        latest_year = existing['source_year'].max()
        latest_week = existing[existing['source_year'] == latest_year]['source_week'].max()
        
        print(f"   Existing data: Year {latest_year}, Week {latest_week}")
        
        # If we're in the same year-week, don't download
        if latest_year == year and latest_week >= week:
            print(f"\n✅ Already have data for Week {week} - skipping download")
            return None
        
        # If current week is newer, download
        print(f"   → New week available: {week} > {latest_week}")
    
    pdf_dir = Path('data_files/owgr_pdfs')
    pdf_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if we already have PDF for the current week
    # OWGR PDFs typically follow pattern: owgr{week:02d}f{year}.pdf
    expected_patterns = [
        f'{year}_owgr{week:02d}f{year}.pdf',
        f'{year}_owgr{week:02d}*.pdf',
        f'owgr{week:02d}f{year}.pdf'
    ]
    
    existing_pdf = None
    for pattern in expected_patterns:
        matches = list(pdf_dir.glob(pattern))
        if matches:
            existing_pdf = matches[0]
            print(f"\n✅ Found existing PDF: {existing_pdf.name}")
            return existing_pdf
    
    # Fetch the latest ranking PDF from the OWGR content API.  The public
    # archive is a Next.js app; scraping its download buttons is brittle, but
    # the Kontent.ai content API exposes the PDF asset URL directly.
    print(f"\n🌐 Looking up the latest OWGR PDF for {year}...")
    import re
    import requests

    kontent_url = "https://deliver.kontent.ai/00be6aeb-6ab1-00f0-f77a-4c8f38e69314/items"
    params = {
        "system.type": "archive_item",
        "elements.published_date[gte]": f"{year}-01-01",
        "elements.published_date[lt]": f"{year + 1}-01-01",
        "depth": "6",
        "limit": "100",
    }
    try:
        response = requests.get(kontent_url, params=params, timeout=30)
        response.raise_for_status()
        items = response.json().get("items", [])
    except Exception as exc:
        print(f"❌ Could not query OWGR archive API: {exc}")
        return None

    items.sort(
        key=lambda item: item.get("elements", {}).get("published_date", {}).get("value", ""),
        reverse=True,
    )
    asset = None
    for item in items:
        candidates = item.get("elements", {}).get("download_rankings", {}).get("value") or []
        if candidates and candidates[0].get("url"):
            asset = candidates[0]
            break

    if not asset:
        print("❌ No ranking PDF asset found in the OWGR archive")
        return None

    filename = asset.get("name") or asset["url"].split("/")[-1]
    filename = filename.replace("/", "_").replace("\\", "_").replace(":", "-")
    match = re.search(r"owgr(\d+)f(\d{4})", filename, re.IGNORECASE)
    if match:
        pdf_week, pdf_year = int(match.group(1)), int(match.group(2))
        if pdf_year < latest_year or (pdf_year == latest_year and pdf_week <= latest_week):
            print(f"\n✅ Latest PDF is Week {pdf_week} {pdf_year}; data already has Week {latest_week} {latest_year}")
            return None

    filepath = pdf_dir / f"{year}_{filename}"
    if filepath.exists():
        print(f"\n✅ Found existing PDF: {filepath.name}")
        return filepath

    print(f"\n🌐 Downloading {filename}...")
    try:
        pdf_response = requests.get(asset["url"], timeout=60)
        pdf_response.raise_for_status()
        filepath.write_bytes(pdf_response.content)
        print(f"   ✓ Saved: {filepath.name} ({len(pdf_response.content) / 1024:.1f} KB)")
        return filepath
    except Exception as exc:
        print(f"❌ Download error: {exc}")
        return None


def update_owgr_rankings(new_pdf_path):
    """Parse new PDF and append to existing rankings."""
    print("\n" + "="*70)
    print("UPDATING OWGR RANKINGS")
    print("="*70)
    
    # Parse the new PDF
    print(f"\n📄 Parsing {new_pdf_path.name}...")
    new_data = parse_owgr_pdf(new_pdf_path)
    
    if new_data is None or new_data.empty:
        print("❌ No data extracted from PDF")
        return False
    
    print(f"   Extracted {len(new_data):,} ranking records")
    
    # Ensure consistent data types for numeric columns
    numeric_cols = [
        'rank_this_week', 'rank_last_week', 'rank_end_prev_year',
        'avg_points', 'total_points', 'events_played_divisor',
        'points_lost', 'points_gained', 'events_played_actual',
        'source_year', 'source_week', 'page_number'
    ]
    
    for col in numeric_cols:
        if col in new_data.columns:
            new_data[col] = pd.to_numeric(new_data[col], errors='coerce')
    
    # Load existing rankings
    existing_file = Path('data_files/owgr_rankings.parquet')
    
    if existing_file.exists():
        print(f"\n📂 Loading existing rankings...")
        existing = pd.read_parquet(existing_file)
        print(f"   {len(existing):,} existing records")
        
        # Ensure existing data also has correct types
        for col in numeric_cols:
            if col in existing.columns:
                existing[col] = pd.to_numeric(existing[col], errors='coerce')
        
        # Check for duplicates (same year/week)
        new_year = new_data.iloc[0]['source_year']
        new_week = new_data.iloc[0]['source_week']
        
        duplicates = existing[
            (existing['source_year'] == new_year) & 
            (existing['source_week'] == new_week)
        ]
        
        if not duplicates.empty:
            print(f"\n⚠️  Found {len(duplicates)} existing records for {new_year} Week {new_week}")
            print("   Removing old data for this week...")
            existing = existing[
                ~((existing['source_year'] == new_year) & 
                  (existing['source_week'] == new_week))
            ]
        
        # Ensure new_data has same column order as existing
        new_data = new_data[existing.columns]
        
        # Append new data
        combined = pd.concat([existing, new_data], ignore_index=True)
    else:
        print(f"\n📝 Creating new rankings file...")
        combined = new_data
    
    # Save updated rankings
    print(f"\n💾 Saving {len(combined):,} total records...")
    combined.to_parquet(existing_file, index=False)
    
    print("✅ Rankings updated")
    return True


def add_player_ids_to_new_data():
    """Add player IDs to OWGR data."""
    print("\n" + "="*70)
    print("ADDING PLAYER IDS")
    print("="*70)
    
    owgr = pd.read_parquet('data_files/owgr_rankings.parquet')
    
    # Load or create registry
    registry = PlayerRegistry()
    
    # Add any new players
    unique_players = owgr[['player_name', 'country']].drop_duplicates()
    
    print(f"\n⚙️  Processing {len(unique_players):,} unique players...")
    
    for idx, row in unique_players.iterrows():
        registry.add_player(
            name=row['player_name'],
            country=row['country'],
            source='owgr',
            check_duplicates=False
        )
    
    registry.save()
    
    # Add player IDs to OWGR data
    owgr['normalized_name'] = owgr['player_name'].apply(normalize_name)
    registry_df = pd.read_parquet('data_files/player_registry.parquet')
    id_map = dict(zip(registry_df['normalized_name'], registry_df['player_id']))
    
    owgr['player_id'] = owgr['normalized_name'].map(id_map)
    owgr = owgr.drop(columns=['normalized_name'])
    
    # Save with IDs
    owgr.to_parquet('data_files/owgr_rankings_with_ids.parquet', index=False)
    
    matched = owgr['player_id'].notna().sum()
    print(f"✅ Added player_id to {matched:,}/{len(owgr):,} records")
    
    return True


def rebuild_features():
    """Rebuild OWGR features for ESPN data."""
    print("\n" + "="*70)
    print("REBUILDING OWGR FEATURES")
    print("="*70)
    
    try:
        # Import and run the feature builder directly
        sys.path.insert(0, str(Path(__file__).parent.parent / 'features'))
        from build_owgr_features import build_owgr_features
        
        df = build_owgr_features()
        
        if df is not None and not df.empty:
            print("✅ Features rebuilt successfully")
            return True
        else:
            print("❌ Feature rebuild returned empty data")
            return False
            
    except Exception as e:
        print(f"❌ Feature rebuild failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run the full weekly update process."""
    print("\n" + "="*70)
    print("🔄 WEEKLY OWGR UPDATE")
    print("="*70)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Step 1: Download latest PDF
        latest_pdf = download_latest_owgr()
        if not latest_pdf:
            print("\n⚠️  No new PDF available - exiting")
            return
        
        # Step 2: Update rankings
        if not update_owgr_rankings(latest_pdf):
            print("\n❌ Failed to update rankings")
            return
        
        # Step 3: Add player IDs
        if not add_player_ids_to_new_data():
            print("\n❌ Failed to add player IDs")
            return
        
        # Step 4: Rebuild features
        if not rebuild_features():
            print("\n❌ Failed to rebuild features")
            return
        
        print("\n" + "="*70)
        print("✅ WEEKLY UPDATE COMPLETE!")
        print("="*70)
        
        # Show summary
        owgr = pd.read_parquet('data_files/owgr_rankings_with_ids.parquet')
        latest_year = owgr['source_year'].max()
        latest_week = owgr[owgr['source_year'] == latest_year]['source_week'].max()
        
        print(f"\nLatest data: Year {latest_year}, Week {latest_week}")
        print(f"Total rankings: {len(owgr):,}")
        print(f"Unique players: {owgr['player_id'].nunique():,}")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
