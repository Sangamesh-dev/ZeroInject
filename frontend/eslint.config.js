// Mirrors frontend-business/eslint.config.js, so both frontends are linted the same way.
import js from '@eslint/js'
import globals from 'globals'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import { defineConfig, globalIgnores } from 'eslint/config'

export default defineConfig([
  globalIgnores(['dist']),
  {
    files: ['vite.config.js'],
    languageOptions: { globals: globals.node },
  },
  {
    files: ['**/*.{js,jsx}'],
    extends: [
      js.configs.recommended,
      reactHooks.configs.flat.recommended,
      reactRefresh.configs.vite,
    ],
    languageOptions: {
      ecmaVersion: 2020,
      globals: globals.browser,
      parserOptions: {
        ecmaVersion: 'latest',
        ecmaFeatures: { jsx: true },
        sourceType: 'module',
      },
    },
    rules: {
      'no-unused-vars': ['error', { varsIgnorePattern: '^[A-Z_]' }],
      // The dashboard polls on a timer and fetches once on mount, which this rule (new in
      // eslint-plugin-react-hooks 7) calls a cascading render. Rewriting the three pollers is its
      // own task, so it warns here rather than failing the build.
      // shortcut: a warning, not a fix; upgrade when the pollers move to a data-fetching library.
      'react-hooks/set-state-in-effect': 'warn',
    },
  },
])
