# Customer Personality Analysis

## Data Cleaning Documentation

### 1. Project overview

This project focuses on cleaning the `marketing_campaign.csv` dataset
before using it for Customer Personality Analysis. The dataset contains
customer information such as income, education, marital status, birth
year, and customer enrollment date.

I used Python in Google Colab with Pandas and NumPy to inspect the data,
identify data-quality issues, make the required corrections, and save a
cleaned copy of the dataset.

The purpose of this step is to make the dataset more consistent and
reliable for further analysis.

### 2. Tools and libraries

The project uses:

-   **Python:** Main programming language.
-   **Google Colab:** Environment used to run the notebook.
-   **Pandas:** Used to load, inspect, clean, and export tabular data.
-   **NumPy:** Imported for numerical operations.
-   **Matplotlib:** Used to create a chart showing missing values.
-   **OS:** Used to create the output folder.

### 3. Step-by-step data cleaning process

#### Step 1: Import the libraries

I first imported the Python libraries needed for the work.

``` python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
```

Pandas handles the dataset, NumPy supports numerical work, Matplotlib
creates visualizations, and OS helps manage output folders.

#### Step 2: Upload the dataset to Google Colab

I uploaded the downloaded CSV file through Colab's file upload option.

``` python
from google.colab import files
uploaded = files.upload()
```

When the upload window appears, I select `marketing_campaign.csv` from
my computer.

#### Step 3: Load the dataset

The file is read using Pandas. The separator is set to a tab (`\t`),
which is important for this dataset because its columns are
tab-separated.

``` python
df = pd.read_csv('marketing_campaign.csv', sep='\t')

print("Dataset loaded successfully!")
print("Shape:", df.shape)
df.head()
```

The `head()` method displays the first five records so I can confirm
that the file has been read correctly.

#### Step 4: Check the dataset structure

I checked the number of rows, number of columns, column names, and a
sample of the records.

``` python
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])
print(df.columns.tolist())

df.head(10)
```

I also used `df.tail()` to inspect the last few records. This gives an
initial understanding of the dataset and helps identify any obvious
loading issues.

#### Step 5: Find missing values

I checked each column to see whether it contained missing values.

``` python
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])
```

This displays only the columns that have missing values, rather than
printing every column.

#### Step 6: Calculate the percentage of missing values

The number of missing values alone does not show how serious the problem
is. I therefore calculated the percentage of missing values in each
column.

``` python
missing_percentage = (df.isnull().sum() / len(df)) * 100
print(missing_percentage[missing_percentage > 0])
```

This helps me understand how much of each affected column is incomplete.

#### Step 7: Visualize missing values

I used a bar chart to get a clearer view of missing values across the
columns.

``` python
df.isnull().sum().plot(
    kind='bar',
    title='Missing Values by Column'
)

plt.ylabel('Number of Missing Values')
plt.show()
```

The chart makes it easier to see which columns need attention.

#### Step 8: Handle missing Income values

The notebook uses the median of the `Income` column to fill missing
Income values. Before filling them, I created an additional column named
`Income_was_missing`. It records whether the original Income value was
missing.

``` python
income_median = df['Income'].median()

df['Income_was_missing'] = df['Income'].isnull()

df['Income'] = df['Income'].fillna(income_median)

print(df['Income'].isnull().sum())
```

I used the median because it is less affected by unusually high or low
values than the mean. The extra indicator column also preserves
information about which records originally had missing Income values.

#### Step 9: Check and remove duplicate records

I first counted exact duplicate rows.

``` python
print("Duplicate rows:", df.duplicated().sum())
```

Then I removed exact duplicate rows and checked whether customer IDs
were repeated.

``` python
before = len(df)
df = df.drop_duplicates()
after = len(df)

print("Duplicates removed:", before - after)
print("Duplicate IDs:", df['ID'].duplicated().sum())
```

In the current notebook, the cleaning summary records zero duplicate
rows removed and zero duplicate customer IDs found. Checking duplicate
IDs separately is useful because two rows can have the same ID without
being exact duplicates.

#### Step 10: Standardize text columns

I inspected the unique values in the `Education` and `Marital_Status`
columns.

``` python
print(df['Education'].unique())
print(df['Marital_Status'].unique())
```

I then removed unnecessary spaces from these text columns.

``` python
text_columns = ['Education', 'Marital_Status']

for col in text_columns:
    df[col] = df[col].str.strip()
```

This helps prevent values with accidental leading or trailing spaces
from being treated as different categories.

#### Step 11: Convert the customer date column

The `Dt_Customer` column contains customer enrollment dates. I converted
it into Pandas datetime format using the date pattern `%d-%m-%Y`.

``` python
df['Dt_Customer'] = pd.to_datetime(
    df['Dt_Customer'],
    format='%d-%m-%Y',
    errors='coerce'
)

print(df['Dt_Customer'].dtype)
```

Using `errors='coerce'` means that values that cannot be interpreted
using the specified format become `NaT` (a missing datetime value). I
checked the converted column to confirm the result.

#### Step 12: Rename the column headers

I changed the column names to lowercase, removed extra spaces around the
names, and replaced spaces between words with underscores.

``` python
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(' ', '_')
)

print(df.columns.tolist())
```

For example, `Marital_Status` becomes `marital_status`. Consistent
column names make later coding easier.

#### Step 13: Check data types

After cleaning the columns, I checked the data types.

``` python
print(df.dtypes)
```

This helps confirm that numerical, text, and date columns have suitable
data types for analysis.

#### Step 14: Identify potential outliers in Income

I first checked the highest and lowest Income values.

``` python
print(df['income'].max())
print(df['income'].min())
```

Next, I used the Interquartile Range (IQR) method to identify potential
Income outliers.

``` python
Q1 = df['income'].quantile(0.25)
Q3 = df['income'].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df['income'] < lower_limit) |
    (df['income'] > upper_limit)
]

print(outliers[['id', 'income']])
```

The IQR is the difference between the third quartile (Q3) and first
quartile (Q1). Values outside the lower and upper limits are flagged as
potential outliers.

I also checked for unusually early birth years:

``` python
print(
    df[df['year_birth'] < 1900][
        ['id', 'year_birth']
    ]
)
```

These checks identify records that may need further investigation. The
notebook flags potential outliers; it does not automatically remove
them.

#### Step 15: Perform final data-quality checks

After the cleaning operations, I checked the final dataset shape,
remaining missing values, duplicate rows, duplicate IDs, and data types.

``` python
print("FINAL DATA QUALITY REPORT")
print("Dataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Rows:", df.duplicated().sum())
print("Duplicate Customer IDs:", df['id'].duplicated().sum())
print("Data Types:")
print(df.dtypes)
```

This final check helps confirm the condition of the dataset after
cleaning.

#### Step 16: Create a folder for the cleaned dataset

I created an output folder named `cleaned_dataset`. The `exist_ok=True`
option prevents an error if the folder already exists.

``` python
os.makedirs('cleaned_dataset', exist_ok=True)
```

#### Step 17: Prepare and export the cleaned dataset

I made a copy of the cleaned DataFrame for export. I converted the date
column back to a readable date string before saving it as a CSV file.

``` python
cleaned_df = df.copy()

cleaned_df['dt_customer'] = (
    cleaned_df['dt_customer'].dt.strftime('%d-%m-%Y')
)

output_path = 'cleaned_dataset/customer_personality_cleaned.csv'

cleaned_df.to_csv(output_path, index=False)

print("Cleaned dataset saved successfully!")
```

The `index=False` option prevents Pandas from adding an extra index
column to the exported file.

#### Step 18: Download the cleaned dataset

Finally, I used the Colab download function to download the cleaned CSV
file to my computer.

``` python
files.download(output_path)
```

The exported file is named `customer_personality_cleaned.csv`.

### 4. Cleaning decisions and observations

The notebook follows these cleaning decisions:

  -----------------------------------------------------------------------
  Data-quality area                   Action taken
  ----------------------------------- -----------------------------------
  Missing Income values               Filled using the median

  Original missing Income information Recorded in `income_was_missing`

  Exact duplicate rows                Checked and removed

  Duplicate customer IDs              Checked separately

  Text columns                        Leading and trailing spaces removed

  Customer date                       Converted to datetime for checking

  Column names                        Converted to lowercase with
                                      underscores

  Income outliers                     Identified using the IQR method

  Unusual birth years                 Records before 1900 checked

  Final dataset                       Quality checks performed and CSV
                                      exported
  -----------------------------------------------------------------------

The notebook's summary cell records the following starting observations:
2,240 original records, 29 original columns, 24 missing Income values
handled, zero duplicate rows removed, and zero duplicate IDs found.
These are the values written in that summary cell; the final row and
column counts should be confirmed from the notebook's actual output
after running all cells.

### 5. Important notes before running the notebook

1.  Upload `marketing_campaign.csv` when Google Colab asks for the file.
2.  The notebook currently contains two dataset-upload and loading
    cells. Use one upload-and-load section, not both unnecessarily. The
    later version that reads the uploaded filename is more flexible.
3.  Run the cells in order because later steps depend on the DataFrame
    created earlier.
4.  The notebook changes column names to lowercase. After that step, use
    names such as `income`, `id`, and `dt_customer`, not the original
    capitalized names.
5.  The IQR section identifies potential outliers but does not remove
    them.
6.  Date values that do not match the specified format may become
    missing datetime values. Review the final missing-value report after
    date conversion.
7.  The summary cell contains some hard-coded starting figures. Compare
    those figures with the actual dataset output if the source CSV
    changes.

### 6. Conclusion

In this project, I followed a step-by-step process to understand and
clean the marketing campaign dataset. I checked missing values, handled
missing Income data, inspected duplicates, standardized text, converted
dates, renamed columns, checked data types, and identified potential
outliers.

After these steps, I performed final data-quality checks and exported
the cleaned data into a separate CSV file. This cleaned dataset can now
be used as the input for the next stage of Customer Personality
Analysis.
