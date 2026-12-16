import subprocess
from .config_data import VALID_INTERVALS

def download_file(underlying, start_date, end_date, interval = "m5"):
    """Download historical data
    
    Parameters
    ----------
    underlying : str
        The underlying asset symbol (e.g., "eurusd").
    start_date : str
        The start date for the data in "YYYY-MM-DD" format.
    end_date : str
        The end date for the data in "YYYY-MM-DD" format.
    interval : str, optional
        The time interval for the data (default is "m5" for 5 minutes).
    """

    underlying = underlying.lower()
    if interval not in VALID_INTERVALS:
        raise ValueError(f"Invalid interval: {interval}. Valid intervals are: {VALID_INTERVALS}")
    
    cmd = [
        "C:\\Program Files\\nodejs\\npx.cmd", "dukascopy-node",
        "-i", underlying,
        "-from", start_date,
        "-to", end_date,
        "-t", interval,
        "-v", "true",
        "-f", "csv",
        "-dir", "data/raw/",
        "-fn", f"{underlying}_{interval}_{start_date}_{end_date}"
    ]
    try:
        subprocess.run(cmd, check=True)
        print("Success")
    except subprocess.CalledProcessError as e:
        print("Failure")
        raise e