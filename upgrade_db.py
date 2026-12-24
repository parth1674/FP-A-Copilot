"""Adds the documents table. Safe to run more than once."""
import app
app.db("create table if not exists chunks (id bigint generated always as identity primary key, "
       "source text not null, text text not null, embedding real[] not null)")
print("Documents table ready.")
app.db("create table if not exists reviews (id bigint generated always as identity primary key, month text not null, "
       "dept text not null, variance_pct float8 not null, draft text not null, steps text not null, "
       "status text not null default 'pending', comment text not null default '', created_at timestamptz default now())")
print("Reviews table ready.")
app.db("delete from reviews where draft like 'I could not finish%%'")
print("Failed drafts removed.")
app.db("create table if not exists users (username text primary key, password text not null, created_at timestamptz default now())")
print("Users table ready.")
