# Публикация проекта на GitHub

Не публикуйте PAT, пароли, `.env`, журналы с токенами или приватные данные.
Если токен был опубликован в сообщении, отзовите его в Settings → Developer settings → Personal access tokens.

Лучший вариант — подключить GitHub в ChatGPT и дать имя репозитория (без токена).
Локально можно сделать так:

```bash
cd Artemov_Arseniy_v2_MPI_OpenMP_CUDA_integrated
git init
git add .
git commit -m "Use shared MPI/OpenMP domain for CUDA backend"
git branch -M main
# предварительно создайте пустой репозиторий на сайте GitHub
git remote add origin https://github.com/<OWNER>/<REPO>.git
git push -u origin main
```

При использовании HTTPS входите через Git Credential Manager или `gh auth login`, не вставляйте секретный ключ в URL или исходники.
