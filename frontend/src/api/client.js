import axios from 'axios';

export const AUTH_TOKEN_KEY = 'medicortex_access_token';
export const AUTH_USER_KEY = 'medicortex_auth_user';

const rawBaseUrl = (import.meta.env.VITE_API_BASE_URL || '').trim();
const baseURL = rawBaseUrl.replace(/\/api\/v1\/?$/i, '').replace(/\/+$/, '');

export const apiClient = axios.create({
  baseURL,
  timeout: 60000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export function getStoredToken() {
  try {
    return window.sessionStorage.getItem(AUTH_TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setStoredSession(token, user) {
  try {
    if (token) {
      window.sessionStorage.setItem(AUTH_TOKEN_KEY, token);
    }
    if (user) {
      window.sessionStorage.setItem(AUTH_USER_KEY, JSON.stringify(user));
    }
  } catch {
    // Ignore storage quota errors in restricted environments
  }
}

export function clearStoredSession() {
  try {
    window.sessionStorage.removeItem(AUTH_TOKEN_KEY);
    window.sessionStorage.removeItem(AUTH_USER_KEY);
  } catch {
    // Ignore storage errors
  }
}

export function getStoredUser() {
  try {
    const raw = window.sessionStorage.getItem(AUTH_USER_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

apiClient.interceptors.request.use((config) => {
  const token = getStoredToken();
  if (token) {
    config.headers = config.headers || {};
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error?.response?.status === 401) {
      clearStoredSession();
      window.dispatchEvent(new CustomEvent('medicortex:unauthorized'));
    }
    return Promise.reject(error);
  }
);

export function formatApiError(error, fallback = 'Request failed. Please inspect your inputs and try again.') {
  if (!error) return fallback;
  const data = error?.response?.data;
  if (typeof data?.detail === 'string') {
    return data.detail;
  }
  if (Array.isArray(data?.detail)) {
    return data.detail
      .map((item) => {
        const loc = Array.isArray(item?.loc) ? item.loc.slice(1).join('.') : '';
        const msg = item?.msg || 'Validation error';
        return loc ? `${loc}: ${msg}` : msg;
      })
      .join(' | ');
  }
  if (typeof data?.message === 'string') {
    return data.message;
  }
  if (error?.message) {
    return error.message;
  }
  return fallback;
}
