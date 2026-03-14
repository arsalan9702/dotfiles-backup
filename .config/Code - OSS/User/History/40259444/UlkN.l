%{
#include <stdio.h>
#include <string.h>
int lineno = 1;
%}

DIGIT      [0-9]
LETTER     [A-Za-z_]
ID         {LETTER}({LETTER}|{DIGIT})*
INT        {DIGIT}+
FLOAT      {DIGIT}+"."{DIGIT}+

%%

\n                      { lineno++; }
[ \t\r]+                ;

/* Keywords */
"auto"|"break"|"case"|"char"|"const"|"continue"|"default"|"do"|"double"|
"else"|"enum"|"extern"|"float"|"for"|"goto"|"if"|"int"|"long"|"register"|
"return"|"short"|"signed"|"sizeof"|"static"|"struct"|"switch"|"typedef"|
"union"|"unsigned"|"void"|"volatile"|"while"
                        { printf("KEYWORD(%s)\n", yytext); }

/* Identifiers */
{ID}                    { printf("ID(%s)\n", yytext); }

/* Numbers */
{FLOAT}                 { printf("FLOAT(%s)\n", yytext); }
{INT}                   { printf("INT(%s)\n", yytext); }

/* Arithmetic operators */
"++"|"--"|"+"|"-"|"*"|"/"|"%" 
                        { printf("ARITH_OP(%s)\n", yytext); }

/* Relational operators */
"<="|">="|"=="|"!="|"<"|">"
                        { printf("REL_OP(%s)\n", yytext); }

/* Logical operators */
"&&"|"||"|"!"
                        { printf("LOG_OP(%s)\n", yytext); }

/* Assignment */
"="                     { printf("ASSIGN\n"); }

/* Bitwise operators */
"&"|"|"|"^"|"~"|"<<"|">>"
                        { printf("BIT_OP(%s)\n", yytext); }

/* Delimiters */
"{"|"}"|"("|")"|"["|"]"|","|";"|":"
                        { printf("DELIM(%s)\n", yytext); }

/* String literal */
\"([^\"\\]|\\.)*\"      { printf("STRING(%s)\n", yytext); }

/* Character literal */
\'([^\'\\]|\\.)\'       { printf("CHAR(%s)\n", yytext); }

/* Comments */
"//".*                  ;
"/*"([^*]|\*+[^*/])*\*+"/"   ;

/* Preprocessor */
"#".*                   { printf("PREPROC(%s)\n", yytext); }

/* Invalid */
.                       { printf("INVALID(%s) at line %d\n", yytext, lineno); }

%%
int yywrap(void){ return 1; }
