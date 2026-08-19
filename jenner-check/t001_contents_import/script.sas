/* Adapted from Air.sas (STEP 1: Importing the Data into SAS) — YogeshSiyyadri/Advanced-Business-Analytics-Airbnb-Columbus-
   Original: PROC IMPORT DATAFILE=REFFILE DBMS=XLSX OUT=WORK.Import; (reads a local ohio.xlsx)
   Adapted: the XLSX source is replaced with a small inline DATALINES sample carrying the same
   Inside-Airbnb-style Columbus, OH listing columns the rest of Air.sas operates on, so PROC CONTENTS
   and the char->numeric rate conversion step run against realistic column shapes without any upload. */

data WORK.Import;
    infile datalines dsd truncover;
    input id neighbourhood_cleansed :$20. room_type :$20. accommodates bathrooms bedrooms beds
          price host_response_rate :$10. host_acceptance_rate :$10. longitude latitude;
    datalines;
1001,Short North,Entire home/apt,4,2,2,2,145,95%,88%,-83.0037,39.9840
1002,German Village,Private room,2,1,1,1,68,100%,92%,-82.9950,39.9520
1003,Clintonville,Entire home/apt,6,2,3,4,210,89%,75%,-83.0198,40.0530
1004,Downtown,Entire home/apt,3,1,1,2,132,,90%,-82.9988,39.9622
1005,Victorian Village,Private room,2,1,1,1,59,97%,,-83.0110,39.9740
1006,Grandview Heights,Entire home/apt,5,2,2,3,175,100%,100%,-83.0295,39.9770
1007,Italian Village,Entire home/apt,4,1,2,2,120,92%,80%,-83.0050,39.9800
1008,Short North,Private room,1,1,1,1,55,88%,70%,-83.0040,39.9845
1009,Olde Towne East,Entire home/apt,8,3,4,5,265,100%,95%,-82.9700,39.9650
1010,Clintonville,Private room,2,1,1,1,49,,,-83.0180,40.0510
;
run;

proc contents data=WORK.Import;
run;
