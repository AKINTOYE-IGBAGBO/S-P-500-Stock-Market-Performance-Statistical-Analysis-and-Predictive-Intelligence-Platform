#!/usr/bin/env python
# coding: utf-8

# In[5]:


get_ipython().run_line_magic('pip', 'install dash')


# In[6]:


import pandas as pd

df=pd.read_csv('S&P 500 Stock Prices 2014-2017.csv')

df


# In[7]:


# Dataset Dimensions

df.info()


# In[8]:


#Summary of Data dimensions

print({'Rows':49772,'Columns':7,'Null_values': 'None'})


# In[9]:


# Change Date column from string to datetime d.type

df['date']=pd.to_datetime(df['date'],errors='coerce')


# In[10]:


df.dtypes


# In[11]:


#Missing date values after conversion
missing_date=df['date'].isnull().sum()

print('Null dates:', missing_date)


# In[12]:


# Unique stock symbols count

unique_symbols=df['symbol'].nunique()


# In[13]:


print('unique_symbol:',unique_symbols )


# In[14]:


# Checking for duplicates

Duplicates=df.duplicated().sum()

print('Duplicate value:',Duplicates)


# In[15]:


duplicate_symbol_date=df[['symbol','date']].duplicated().sum()

print('Symbol date duplicate:',duplicate_symbol_date)


# In[16]:


# Missing open, high and low values

mising_open_values=df['open'].isnull().sum()
mising_high_values=df['high'].isnull().sum()
mising_low_values=df['low'].isnull().sum()
mising_close_values=df['close'].isnull().sum()

print(' Missing Values')

print (f"""Open Values:{mising_open_values}
High Values:{mising_high_values}
Low Values:{mising_low_values}
Close Values:{mising_close_values}""")



# In[17]:


# Checking for Zero Volume 

zero_volume=df[df['volume']==0]

print('Zero Volume Shares:',zero_volume )


# In[18]:


zero_volume_count=zero_volume.count()
print('Zero Volume Shares:',zero_volume_count)


# In[19]:


# Incomplete stock History

records_per_stock=df.groupby('symbol').size()
print(records_per_stock)


# In[20]:


max_records=records_per_stock.max()
incomplete_stock_history=records_per_stock.count() < max_records

print('Incomplete stock History')
print(incomplete_stock_history)


# In[21]:


max_records=records_per_stock.max()
incomplete_stock_history=records_per_stock[records_per_stock < max_records]

print('Incomplete stock History')
print(incomplete_stock_history)


# In[22]:


# Date Range

print ('Date Range')

start_date=df['date'].min()
end_date=df['date'].max()

print(f"""Start:{start_date}
End:{end_date}""")


# In[23]:


# Unusual and extreme price identification using IQR Method

price_cols=['open','high','low','close']

for col in price_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    iqr_outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]

    print(f"\n{col}:")
    print(' Unusual and Extreme Price ')
    print(f"""IQR Range: {lower_bound:,.2f} | {upper_bound:,.2f}
    IQR Outliers: {len(iqr_outliers)} rows""")


# In[24]:


# count of negative price

price_cols=['open','high','low','close']

for col in price_cols:
    negative_price_rows=(df[col]<= 0).sum()

    print(f"\n{col}:")
    print(f" Unusual Price Rows: {negative_price_rows}")



# In[25]:


# Stock symbols

stock_symbols=df['symbol'].unique()

print(stock_symbols)


# In[26]:


# Ordering by Date and Stock symbols
df['date']=pd.to_datetime(df['date'],errors='coerce')
df=df.sort_values(by=['date','symbol']).reset_index(drop=True)


# In[27]:


df.head(20)


# In[28]:


# Handling Missing Values

# 1. Show all rows that have at least one missing value
missing_rows = df[df.isna().any(axis=1)]

print(missing_rows.head(11))


# In[29]:


# 2. Evaluate average percentage change from close price

import numpy as np

target_symbols=['VRTX','REGN','WRK','DHR','ES','O','UA','FTV','BHF']
sub = df[df['symbol'].isin(target_symbols)]


close = sub['close'].to_numpy()
open_ = sub['open'].to_numpy()
high  = sub['high'].to_numpy()
low   = sub['low'].to_numpy()

avg_open_pct = np.nanmean(((open_ - close) / close) * 100)
avg_high_pct = np.nanmean(((high - close) / close) * 100)
avg_low_pct  = np.nanmean(((low - close) / close) * 100)

print(f"Combined Average for {target_symbols}:")
print(f"""Close -> Open: {avg_open_pct:.2f}%
Close -> High: {avg_high_pct:.2f}%"
Close -> Low:  {avg_low_pct:.2f}%""")



# In[30]:


# Fill the missing values

df['open'] = df['open'].fillna(df['close'] * (1 + avg_open_pct))
df['high'] = df['open'].fillna(df['close'] * (1 + avg_high_pct))
df['low'] = df['low'].fillna(df['close'] * (1 + avg_low_pct))


# In[31]:


# check missing values after filling

mising_open_values=df['open'].isnull().sum()
mising_high_values=df['high'].isnull().sum()
mising_low_values=df['low'].isnull().sum()
mising_close_values=df['close'].isnull().sum()

print(' Missing Values')

print (f"""Open Values:{mising_open_values}
High Values:{mising_high_values}
Low Values:{mising_low_values}
Close Values:{mising_close_values}""")


# #### Data Preparation

# In[32]:


# Creating fields for analysis


df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month_name()
df['quarter'] = df['date'].dt.quarter

df['daily_price_change'] = df.groupby('symbol')['close'].diff()
df['daily_pct_return'] = df.groupby('symbol')['close'].pct_change() * 100

df['daily_range'] = df['high'] - df['low']



# In[33]:


# Moving averages per month,quarter and annual trading days

df['ma_20'] = df.groupby('symbol')['close'].transform(lambda s: s.rolling(window=10, min_periods=1).mean())
df['ma_50'] = df.groupby('symbol')['close'].transform(lambda s: s.rolling(window=20, min_periods=1).mean())
df['ma_200'] = df.groupby('symbol')['close'].transform(lambda s: s.rolling(window=100, min_periods=1).mean())


# In[34]:


df


# In[35]:


# Save file after cleaningg ad reparation

df.to_csv('S & P Stock Prics 2014-2017 (cleaned).csv',index=False)

print("Rows and columns:",df.shape)


# ### Stock and Market Analysis

# In[36]:


import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


# In[37]:


# Which stocks recorded the highest closing prices?

top_10_close = df.groupby('symbol')['close'].max().sort_values(ascending=False).head(10)

print(top_10_close)



# PCLN , AMZN, GOOGL, GOOG records the highest average closing price above $ 1000 closing price

# In[38]:


# Visualization

plt.figure(figsize=(7,5))
plt.bar (top_10_close.index ,top_10_close.values)
plt.title('TOP 10  RECORDED CLOSING PRICE SYMBOLS')
plt.xlabel=('Symbols')
plt.ylabel=('Close Price')
plt.show()


# In[39]:


# 2. Which stocks recorded the highest and lowest percentage returns?

top_10_pct_return= df.groupby('symbol')['daily_pct_return'].max().sort_values(ascending=False).head(10)
lowest_10_pct_return= df.groupby('symbol')['daily_pct_return'].min().sort_values(ascending=True).head(10)
print('Top 10 Daily Percentage Returns')
print(top_10_pct_return)
print(" Lowest  Daily Percentage Returns")
print(lowest_10_pct_return)


# LNT experienced both the largest positive (+100.95%) and one of the largest negative (-49.45%) daily returns, suggesting a corporate action such as a stock split, merger adjustment, or data anomaly rather than normal market trading.
# AMD, NVDA, and VRTX recorded some of the strongest positive daily gains, reflecting periods of significant market revaluation or company-specific news.
# The largest declines were concentrated in NI, EBAY, DISCK, and DISCA, each showing losses exceeding 50% in a single trading day.
# WMB appears on both the gainers and losers lists, indicating exceptionally high volatility during the analyzed period.

# In[40]:


#Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.bar (top_10_pct_return.index ,top_10_pct_return.values,color='Red')
ax1.set_title('TOP 10 HIGHEST DAILY RETURN (%)')
ax1.set_xlabel=('Symbols')
ax1.set_ylabel=('Pct Return')

ax2.bar (lowest_10_pct_return.index ,lowest_10_pct_return.values,color='green')
ax2.set_title('TOP 10 LOWEST DAILY RETURN(%)')
ax2.set_xlabel=('Symbols')
ax2.set_ylabel=('Pct Return')

plt.tight_layout()
plt.show()


# In[41]:


# 3. Which stocks experienced the greatest price volatility (yearly)?

price_volatility = (df.groupby('symbol')['daily_pct_return'].std() * np.sqrt(252)).sort_values(ascending=False).head(10)
print(price_volatility)


# CHK (Chesapeake Energy) exhibited the highest day-to-day price volatility among all stocks in the dataset.
# Energy-related stocks dominate the list:CHK,FCX,WMB,MRO,RRC,BHGE
# 
# AMD ranks second, reflecting substantial price swings during the 2014-2017 period.
# LNT, WMB, EVHC, and BHGE previously appeared among the extreme gainers or losers, reinforcing their high-risk, high-volatility characteristics.

# In[42]:


#Visualisation
plt.figure(figsize=(7,5))
plt.bar (price_volatility.index ,price_volatility.values,color='red')
plt.title('TOP 10 STOCK WITH THE HIGHEST PRICE VOLATILITY')
plt.xlabel=('Symbols')
plt.ylabel=('Price Volatility')
plt.show()


# #####  Risk & Uncertainty: Volatility measures how widely and unpredictably a stock's price swings around its average return. Higher annualized volatility means greater price uncertainty. Over half of the stocks on this list (CHK, BHGE, WMB, MRO, RRC) are in the oil, gas, and energy sector, which historically experiences sharp price swings tied to commodity prices.

# In[43]:


# 4.How did selected stocks perform between 2014 and 2017?
performance = (df.groupby("symbol").agg(start_price=("close", "first"),end_price=("close", "last")))

top_10_performance_pct= (
    (performance["end_price"] /
     performance["start_price"] - 1) * 100).sort_values(ascending=False).head(10)

print('TOP 10 STOCK HIGHEST PERFORMANCE')
print(top_10_performance_pct)


# ##### Stock performance measures how much a company's share price—and the total money invested in it—has grown or shrunk over a specific period.NVDA (NVIDIA) was the standout performer, gaining more than 1,100% over the four-year period.Technology-related stocks such as NVDA, AVGO, EA, and NFLX dominated the top performers. 

# In[44]:


# Low Performers
bottom_10_performance_pct= (
    (performance["end_price"] /
     performance["start_price"] - 1) * 100).sort_values().head(10)

print('BOTTOM 10 STOCK HIGHEST PERFORMANCE')
print(bottom_10_performance_pct)


# #### CHK (Chesapeake Energy) experienced the largest decline, losing over 85% of its value during the period.Several energy and media stocks were among the weakest performers.

# In[45]:


#Visualization

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.bar (top_10_performance_pct.index ,top_10_performance_pct.values,color='green')
ax1.set_title('TOP 10 STOCK PERFORMANCE')
ax1.set_xlabel=('Symbols')
ax1.set_ylabel=('Performance_pct')

ax2.bar (bottom_10_performance_pct.index ,bottom_10_performance_pct.values,color='red')
ax2.set_title('BOTTOM 10 STOCK PERFORMANCE')
ax2.set_xlabel=('Symbols')
ax2.set_ylabel=('Performance_pct')

plt.tight_layout()
plt.show()


# In[46]:


# 5. Which stocks recorded the highest trading volumes?

top_10_trading_volumes=df.groupby('symbol')['volume'].max().sort_values(ascending=False).head(10)

print("TOP 10 TRADING VOLUME")
print(top_10_trading_volumes)


# VZ (Verizon Communications) had the highest trading volume, with more than 618 million shares, making it the most actively traded stock during thia period.
# 
# GE (General Electric) and BAC (Bank of America) ranked second and third, respectively, reflecting strong investor activity and liquidity.
# 
# Technology giants AAPL (Apple) and MSFT (Microsoft) appear in the top ten, demonstrating sustained market interest and high liquidity.
# AMD, which also appeared among the most volatile stocks, combined high trading activity with substantial price fluctuations.
# 
# The list spans several sectors, including telecommunications (VZ), financial services (BAC), healthcare (PFE), energy (MRO, KMI), and technology (AAPL, AMD, AMAT, MSFT).

# In[47]:


plt.figure(figsize=(7,5))
plt.bar (top_10_trading_volumes.index ,top_10_trading_volumes.values)
plt.title('TOP 10 TRADING VOLUME')
plt.xlabel=('Symbols')
plt.ylabel=('Volume')
plt.show()


# In[48]:


# 6. How did stock prices vary across months and years?

yearly_avg = df.groupby("year")["close"].mean()

print(yearly_avg)


# The average closing price increased steadily across the four-year period.
# 
# Average prices rose from 76.97  in   2014  to  98.80  dollars in 2017, indicating an overall upward trend in stock valuations.
# 
# The largest increase occurred between 2016 and 2017, when the average closing price rose from $85.25 to $98.80.
# 
# This trend suggests that, on average, stocks in the dataset experienced positive price appreciation over the study period.

# In[49]:


# Visualuzation 

fig=px.line(x=yearly_avg.index,y=yearly_avg.values,
            title ='AVERAGE CLOSING PRICE PER YEAR',
            labels={"x":'Year',"y":'Average Close Price($)'})
fig.update_xaxes(type="category")
fig.show(renderer="browser")


# In[50]:


month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

monthly_avg = (
    df.groupby("month")["close"]
    .mean()
    .reindex(month_order)
)

print(monthly_avg)


# In[51]:


plt.figure(figsize=(16,5))
plt.bar (monthly_avg.index ,monthly_avg.values)
plt.title('AVERAGE MONTHLY STOCK PRICE')
plt.xlabel=('Month')
plt.ylabel=('close($)')
plt.show()


# In[52]:


# 7.Which stocks experienced the largest daily price changes?

top_10_daily_price_change=df.groupby('symbol')['daily_price_change'].max().sort_values(ascending=False).head(10)

print('TOP 10 STOCK WITH THE LARGEST DAILY PRICE CHANGE')
print(top_10_daily_price_change)


# December recorded the highest average closing price at $90.38.
# 
# January had the lowest average closing price at $80.76.
# 
# Average closing prices increased steadily from January through August.
# 
# There was a slight decline in September (from $88.07 to $86.98), followed by recovery in October and continued growth through November and December.
# 
# The difference between the highest and lowest monthly averages was approximately $9.62, indicating stronger market performance toward the end of the year.

# In[53]:


# Visualization

plt.figure(figsize=(7,5))
plt.bar (top_10_daily_price_change.index ,top_10_daily_price_change.values)
plt.title('TOP 10 STOCK WITH THE LARGEST DAILY PRICE CHANGE ')
plt.xlabel=('Symbols')
plt.ylabel=('Daily price change')
plt.show()


# In[54]:


# Comparative Analysis
# Closing trends
selected_symbols=['NVDA','AMZN','VZ','CHK','NI']

sub_df = df[df['symbol'].isin(selected_symbols)].copy()
sub_df['date'] = pd.to_datetime(sub_df['date'])
sub_df = sub_df.sort_values(['symbol', 'date'])

summary = sub_df.groupby('symbol').agg(
    Start_Close=('close', 'first'),
    End_Close=('close', 'last'),
    Lowest_Close=('close', 'min'),
    Highest_Close=('close', 'max')
)

# Display rounded summary table
print(summary.round(2).to_markdown())


# In[55]:


# Daily percentages and Trading Volumes

sub_df['daily_return'] = sub_df.groupby('symbol')['close'].pct_change() * 100

# 4. Build Summary Table
summary = sub_df.groupby('symbol').agg(
    Avg_Daily_Return_Pct=('daily_return', 'mean'),
    Max_Daily_Gain_Pct=('daily_return', 'max'),
    Max_Daily_Loss_Pct=('daily_return', 'min'),
    Avg_Daily_Volume=('volume', 'mean'),
    Total_Volume=('volume', 'sum')
)

print(summary.round(2).to_markdown())


# In[56]:


# Price Volatility
sub_df['rolling_vol_30d'] = (
    sub_df.groupby('symbol')['daily_pct_return']
    .transform(lambda x: x.rolling(30).std())
)
vol_summary = sub_df.groupby('symbol').agg(
    Daily_Volatility_Pct=('daily_pct_return', 'std'),
    Peak_30D_Volatility_Pct=('rolling_vol_30d', 'max'),
    Min_30D_Volatility_Pct=('rolling_vol_30d', 'min')
)

# Annualized Volatility (252 trading days per year)
vol_summary['Annualized_Volatility_Pct'] = vol_summary['Daily_Volatility_Pct'] * np.sqrt(252)

# Reorder columns cleanly and display
vol_summary = vol_summary[['Daily_Volatility_Pct', 'Annualized_Volatility_Pct', 'Peak_30D_Volatility_Pct', 'Min_30D_Volatility_Pct']]
print(vol_summary.round(2).to_markdown())


# In[57]:


# Moving Averages

sub_df['MA_50'] = sub_df.groupby('symbol')['close'].transform(lambda x: x.rolling(50).mean())
sub_df['MA_200'] = sub_df.groupby('symbol')['close'].transform(lambda x: x.rolling(200).mean())

ma_summary = sub_df.groupby('symbol').agg(
    End_Close=('close', 'last'),
    End_MA_50=('MA_50', 'last'),
    End_MA_200=('MA_200', 'last'),
    Pct_Days_Above_200MA=('close', lambda x: (x > x.rolling(200).mean()).mean() * 100)
)

# Determine final trend signal
ma_summary['Final_Trend_Signal'] = ma_summary.apply(
    lambda row: 'Bullish (50D > 200D)' if row['End_MA_50'] > row['End_MA_200'] else 'Bearish (50D < 200D)',
    axis=1
)

print(ma_summary.round(2).to_markdown())


# #### DASHBOARD 

# In[58]:


# Market Overview

# KPI calculations

total_trading_records= len(df)

print(total_trading_records)


# In[59]:


# Market Overview 

complete_stock_history=records_per_stock[records_per_stock==max_records]

print(complete_stock_history)


# In[60]:


csh_dist=len(complete_stock_history)
print(csh_dist)


# In[61]:


ish_dist=len(incomplete_stock_history)
print(ish_dist)


# In[62]:


# Status HISTORY Consistency

status_counts = pd.Series({
    "Complete History": len(complete_stock_history),
    "Incomplete History": len(incomplete_stock_history)
})
print(status_counts )


# In[80]:


# Highest Trading volume period

max_vol_date = df["date"].max()
max_vol_value = df["volume"].max()

print(max_vol_date,max_vol_value)


# In[63]:


# Symbol distribution Visualization
data= pd.DataFrame({
    'Stock History Status': ['Complete', 'Incomplete'],
    'Count': [479, 26] })

fig = px.pie(
    data,
    names='Stock History Status',
    values='Count',
    title='Complete vs Incomplete Stock History',
    color='Stock History Status',
    color_discrete_map={
        'Complete': 'green',
        'Incomplete': 'red'
    }
)

fig.show(renderer="browser")


# In[ ]:





# In[64]:


# Market Overview Preparation

df['trade_turnover']=df['close']  * df['volume']

yearly_turnover= (df.groupby("year")["trade_turnover"].mean()/1e6).reset_index()
print('Trade Turnover($(M))')
print(yearly_turnover)


# In[65]:


fig = px.bar(
    yearly_turnover,
    x="year",
    y="trade_turnover",
    title="TOTAL TRADE TURNOVER PER YEAR",
    labels={
        "year": "Year",
        "trade_turnover": "Total Trade Turnover ($(M))"
    }
)

fig.update_xaxes(type="category")

fig.show(renderer="browser")


# In[67]:


from plotly.subplots import make_subplots
import plotly.graph_objects as go

# KPI values
total_stock_symbols = 505
total_trading_records = 497472
date_range = '2014-2017'

fig = make_subplots(
    rows=3, cols=4,
    subplot_titles=(
        '', '', '',
        'Top 10 Average Closing Price',
        'Stock symbol distribution',
        'General market overview'
    ),
    specs=[
        [{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}, None],
        [{"type": "bar", "colspan": 2}, None, {"type": "pie", "colspan": 2}, None],
        [{"type": "bar", "colspan": 4}, None, None, None]
    ],
    vertical_spacing=0.12
)

# KPI 1 - Total Symbols
fig.add_trace(
    go.Indicator(
        mode="number",
        value=total_stock_symbols,
        title={"text": "Symbols"}
    ),
    row=1, col=1
)

# KPI 2 - Trading Records
fig.add_trace(
    go.Indicator(
        mode="number",
        value=total_trading_records,
        title={"text": "Records"}
    ),
    row=1, col=2
)

# KPI 3 - Date Range
fig.add_trace(
    go.Indicator(
        mode="number",
        value=2017,
        number={"prefix": "2014 - ", "valueformat": "04d"},
        title={"text": "Date"}
    ),
    row=1, col=3
)

# Bar Chart 
fig.add_trace(
    go.Bar(
        x=top_10_close.index,
        y=top_10_close.values,
        marker_color="blue"
    ),
    row=2, col=1
)

# Pie Chart 
fig.add_trace(
    go.Pie(
        labels=status_counts.index,
        values=status_counts.values,
        name='Stock History Status'
    ),
    row=2, col=3
)

# Bottom Bar Chart 
fig.add_trace(
    go.Bar(
        x=yearly_turnover["year"],
        y=yearly_turnover["trade_turnover"],
        marker_color="blue"
    ),
    row=3, col=1
)

fig.update_layout(
    title="Market Overview",
    height=900,
    template="plotly_white",
    showlegend=False
)

fig.show(renderer="browser")



# In[72]:


import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Load cleaned dataset
df = pd.read_csv('S & P Stock Prics 2014-2017 (cleaned).csv')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['symbol', 'date']).reset_index(drop=True)
df['trade_turnover'] = df['close'] * df['volume']
df['rolling_vol_30d'] = df.groupby('symbol')['daily_pct_return'].transform(
    lambda x: x.rolling(30).std() * np.sqrt(252)
)

symbols = ['NVDA', 'AMZN', 'VZ', 'CHK', 'NI']
sub = df[df['symbol'].isin(symbols)]

# ==============================================================================
# PAGE 1: MARKET OVERVIEW
# ==============================================================================
records_per_stock = df.groupby('symbol').size()
status_counts = pd.Series({
    "Complete History": (records_per_stock == records_per_stock.max()).sum(),
    "Incomplete History": (records_per_stock < records_per_stock.max()).sum()
})
avg_close_sel = sub.groupby('symbol')['close'].mean().sort_values(ascending=False)
yearly_turnover = (df.groupby('year')['trade_turnover'].mean() / 1e6).reset_index()

fig1 = make_subplots(
    rows=3, cols=3,
    subplot_titles=(
        '', '', '',
        'Average Closing Price (Selected Stocks)', 'Stock Symbol Distribution', '',
        'General Market Overview: Average Yearly Turnover ($M)', '', ''
    ),
    specs=[
        [{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}],
        [{"type": "bar", "colspan": 2}, None, {"type": "pie"}],
        [{"type": "bar", "colspan": 3}, None, None]
    ],
    vertical_spacing=0.14
)

fig1.add_trace(go.Indicator(mode="number", value=df['symbol'].nunique(), title={"text": "Total Stock Symbols"}), row=1, col=1)
fig1.add_trace(go.Indicator(mode="number", value=len(df), title={"text": "Total Trading Records"}), row=1, col=2)
fig1.add_trace(go.Indicator(mode="number", value=2017, number={"prefix": "2014 - ", "valueformat": "04d"}, title={"text": "Available Date Range"}), row=1, col=3)

fig1.add_trace(go.Bar(x=avg_close_sel.index, y=avg_close_sel.values, marker_color='#2563eb'), row=2, col=1)
fig1.add_trace(go.Pie(labels=status_counts.index, values=status_counts.values, hole=0.4), row=2, col=3)
fig1.add_trace(go.Bar(x=yearly_turnover['year'].astype(str), y=yearly_turnover['trade_turnover'], marker_color='#0d9488'), row=3, col=1)

fig1.update_layout(title="Page 1: Market Overview", height=900, template="plotly_white", showlegend=False)
fig1.write_html("page1_market_overview.html")
fig1.show(renderer="browser")

# ==============================================================================
# PAGE 2: STOCK PRICE PERFORMANCE (With Symbol Dropdown & Date Range Slider)
# ==============================================================================
fig2 = make_subplots(
    rows=3, cols=1, shared_xaxes=True,
    subplot_titles=("Closing Price & Moving Averages (20D, 50D, 200D)", "Open / High / Low / Close (OHLC)", "Daily Price Movements ($)"),
    vertical_spacing=0.08
)

buttons_p2 = []
traces_per_sym_p2 = 6

for i, sym in enumerate(symbols):
    d = sub[sub['symbol'] == sym]
    vis = (i == 0)
    fig2.add_trace(go.Scatter(x=d['date'], y=d['close'], name='Close', visible=vis, line=dict(color='#1e293b')), row=1, col=1)
    fig2.add_trace(go.Scatter(x=d['date'], y=d['ma_20'], name='MA 20', visible=vis, line=dict(color='#10b981')), row=1, col=1)
    fig2.add_trace(go.Scatter(x=d['date'], y=d['ma_50'], name='MA 50', visible=vis, line=dict(color='#f59e0b')), row=1, col=1)
    fig2.add_trace(go.Scatter(x=d['date'], y=d['ma_200'], name='MA 200', visible=vis, line=dict(color='#ef4444')), row=1, col=1)
    fig2.add_trace(go.Ohlc(x=d['date'], open=d['open'], high=d['high'], low=d['low'], close=d['close'], name='OHLC', visible=vis), row=2, col=1)
    fig2.add_trace(go.Bar(x=d['date'], y=d['daily_price_change'], name='Daily Change ($)', visible=vis, marker_color='#3b82f6'), row=3, col=1)

    mask = [False] * (len(symbols) * traces_per_sym_p2)
    for j in range(traces_per_sym_p2):
        mask[i * traces_per_sym_p2 + j] = True
    buttons_p2.append(dict(label=sym, method="update", args=[{"visible": mask}]))

fig2.update_layout(
    title="Page 2: Stock Price Performance", height=950, template="plotly_white",
    xaxis_rangeslider_visible=False, xaxis2_rangeslider_visible=False,
    xaxis3=dict(rangeslider=dict(visible=True), type="date"),
    updatemenus=[dict(active=0, buttons=buttons_p2, x=0.0, y=1.08, xanchor="left")]
)
fig2.write_html("page2_price_performance.html")
fig2.show(renderer="browser")

# ==============================================================================
# PAGE 3: RETURNS AND VOLATILITY
# ==============================================================================
fig3 = make_subplots(
    rows=2, cols=2,
    subplot_titles=("Daily Percentage Returns (%)", "Return Distribution (%)", "Historical 30D Annualized Volatility (%)", "Average Daily Return vs. Annualized Volatility")
)

for sym in symbols:
    d = sub[sub['symbol'] == sym]
    fig3.add_trace(go.Scatter(x=d['date'], y=d['daily_pct_return'], name=sym), row=1, col=1)
    fig3.add_trace(go.Histogram(x=d['daily_pct_return'], name=sym, opacity=0.6, showlegend=False), row=1, col=2)
    fig3.add_trace(go.Scatter(x=d['date'], y=d['rolling_vol_30d'], name=sym, showlegend=False), row=2, col=1)

comp = sub.groupby('symbol').agg(
    avg_ret=('daily_pct_return', 'mean'),
    vol=('daily_pct_return', lambda x: x.std() * np.sqrt(252))
).reset_index()

fig3.add_trace(go.Scatter(
    x=comp['vol'], y=comp['avg_ret'], mode='markers+text', text=comp['symbol'],
    textposition='top center', marker=dict(size=14, color='#2563eb'), showlegend=False
), row=2, col=2)

fig3.update_layout(title="Page 3: Returns and Volatility", height=850, template="plotly_white", barmode='overlay')
fig3.write_html("page3_returns_volatility.html")
fig3.show(renderer="browser")

# ==============================================================================
# PAGE 4: TRADING VOLUME ANALYSIS (With Symbol Dropdown & Date Range Slider)
# ==============================================================================
fig4 = make_subplots(
    rows=2, cols=2,
    subplot_titles=("Trading Volume Trends", "Average Trading Volume by Stock", "Volume vs. Daily Price Movement (%)", "Volume Extremes (Max vs Min)"),
    specs=[[{"colspan": 2}, None], [{}, {}]]
)

vol_agg = sub.groupby('symbol')['volume'].agg(['mean', 'max', 'min']).reset_index()
fig4.add_trace(go.Bar(x=vol_agg['symbol'], y=vol_agg['mean'], name='Avg Volume', marker_color='#2563eb'), row=2, col=1)
fig4.add_trace(go.Bar(x=vol_agg['symbol'], y=vol_agg['max'], name='Max Volume', marker_color='#10b981'), row=2, col=2)
fig4.add_trace(go.Bar(x=vol_agg['symbol'], y=vol_agg['min'], name='Min Volume', marker_color='#ef4444'), row=2, col=2)

buttons_p4 = []
for i, sym in enumerate(symbols):
    d = sub[sub['symbol'] == sym]
    vis = (i == 0)
    fig4.add_trace(go.Scatter(x=d['date'], y=d['volume'], name=f'{sym} Volume', visible=vis, line=dict(color='#0284c7')), row=1, col=1)
    fig4.add_trace(go.Scatter(x=d['volume'], y=d['daily_pct_return'], mode='markers', name=f'{sym} Vol vs Return', visible=vis, marker=dict(opacity=0.6)), row=2, col=1)

    mask = [True, True, True] + [False] * (len(symbols) * 2)
    mask[3 + i * 2] = True
    mask[3 + i * 2 + 1] = True
    buttons_p4.append(dict(label=sym, method="update", args=[{"visible": mask}]))

fig4.update_layout(
    title="Page 4: Trading Volume Analysis", height=850, template="plotly_white",
    xaxis=dict(rangeslider=dict(visible=True), type="date"),
    updatemenus=[dict(active=0, buttons=buttons_p4, x=0.0, y=1.1, xanchor="left")]
)
fig4.write_html("page4_trading_volume.html")
fig4.show(renderer="browser")


# In[3]:


# ==============================================================================
# EXPORT COMBINED OFFLINE DASHBOARD
# ==============================================================================
html_p1 = fig1.to_html(full_html=False, include_plotlyjs=True)
html_p2 = fig2.to_html(full_html=False, include_plotlyjs=False)
html_p3 = fig3.to_html(full_html=False, include_plotlyjs=False)
html_p4 = fig4.to_html(full_html=False, include_plotlyjs=False)

html_template = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8" />
    <title>S&P 500 Interactive Dashboard (2014–2017)</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; }}
        .navbar {{ background: #1e293b; padding: 14px 24px; display: flex; gap: 12px; position: sticky; top: 0; z-index: 1000; }}
        .tab-btn {{ background: #334155; color: #f8fafc; border: none; padding: 10px 18px; border-radius: 6px; cursor: pointer; font-size: 14px; font-weight: 500; }}
        .tab-btn.active {{ background: #2563eb; }}
        .page {{ visibility: hidden; height: 0; overflow: hidden; padding: 0 20px; }}
        .page.active {{ visibility: visible; height: auto; overflow: visible; padding: 20px; }}
    </style>
</head>
<body>
    <div class="navbar">
        <button class="tab-btn active" onclick="showPage('p1', this)">Page 1: Market Overview</button>
        <button class="tab-btn" onclick="showPage('p2', this)">Page 2: Price Performance</button>
        <button class="tab-btn" onclick="showPage('p3', this)">Page 3: Returns & Volatility</button>
        <button class="tab-btn" onclick="showPage('p4', this)">Page 4: Trading Volume</button>
    </div>

    <div id="p1" class="page active">{html_p1}</div>
    <div id="p2" class="page">{html_p2}</div>
    <div id="p3" class="page">{html_p3}</div>
    <div id="p4" class="page">{html_p4}</div>

    <script>
        function showPage(pageId, btn) {{
            document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            const activePage = document.getElementById(pageId);
            activePage.classList.add('active');
            btn.classList.add('active');

            if (window.Plotly) {{
                activePage.querySelectorAll('.plotly-graph-div').forEach(plot => {{
                    Plotly.Plots.resize(plot);
                }});
            }}
        }}
    </script>
</body>
</html>
"""

with open("sp500_dashboard.html", "w", encoding="utf-8") as f:
    f.write(html_template)

print("Dashboard saved to sp500_dashboard.html")


# In[ ]:




