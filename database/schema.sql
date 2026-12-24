create table budgets (dept text primary key, amount numeric not null);
create table transactions (id bigint generated always as identity primary key, date date not null,
  dept text not null references budgets, amount numeric not null check (amount > 0), note text default '');
create table chats (id bigint generated always as identity primary key, created_at timestamptz default now(),
  question text not null, answer text, steps text);
-- only the server (secret key) can read or write
alter table budgets enable row level security;
alter table transactions enable row level security;
alter table chats enable row level security;

insert into budgets values ('Engineering',120000),('Marketing',70000),('Sales',90000),('Cloud',45000),('Operations',30000);
insert into transactions (date, dept, amount, note)
select d::date, dept, round((amount / 30 * (0.75 + random() * 0.55))::numeric), 'demo'
from budgets, generate_series(date_trunc('month', now()), now(), interval '1 day') d;
insert into transactions (date, dept, amount, note) values (current_date, 'Marketing', 14000, 'demo spike');
