export const appUrl = import.meta.env.DEV
  ? window.location.origin
  : new URL(import.meta.env.BASE_URL, window.location.origin).href
