export const colors = ["#fa444b", "#5eb4ff", "#eeb95a", "#a895fa"];
export function CarArt() {
  return (
    <svg
      className="hero-car"
      viewBox="0 0 760 350"
      role="img"
      aria-label="Original graphite and vermilion prototype racing car"
    >
      <defs>
        <linearGradient
          id="metal"
          x2=".7"
          y2="1"
          gradientUnits="objectBoundingBox"
        >
          <stop stopColor="#e9e4df" />
          <stop offset=".19" stopColor="#8a8990" />
          <stop offset=".33" stopColor="#33363b" />
          <stop offset=".65" stopColor="#27282e" />
          <stop offset="1" stopColor="#08090b" />
        </linearGradient>
        <linearGradient id="paint" x2="0" y2="1">
          <stop stopColor="#ff7975" />
          <stop offset=".32" stopColor="#ff343a" />
          <stop offset=".78" stopColor="#a60917" />
          <stop offset="1" stopColor="#53040d" />
        </linearGradient>
        <linearGradient id="glass" x2=".8" y2="1">
          <stop stopColor="#b6c1cc" />
          <stop offset=".22" stopColor="#545968" />
          <stop offset=".68" stopColor="#151820" />
          <stop offset="1" stopColor="#383c42" />
        </linearGradient>
        <radialGradient id="rubber">
          <stop offset=".67" stopColor="#161619" />
          <stop offset=".78" stopColor="#09090a" />
          <stop offset=".93" stopColor="#343438" />
          <stop offset="1" stopColor="#101012" />
        </radialGradient>
        <filter id="shadow">
          <feGaussianBlur stdDeviation="7" />
        </filter>
        <g id="wheel">
          <ellipse rx="49" ry="52" fill="url(#rubber)" stroke="#656469" />
          <ellipse
            rx="33"
            ry="36"
            fill="#242529"
            stroke="#8b8888"
            strokeWidth="2"
          />
          {Array.from({ length: 12 }, (_, i) => (
            <path
              key={i}
              transform={`rotate(${i * 30})`}
              d="M-3 -7 L-8 -32 L-2 -34 L3 -9Z"
              fill="#81838a"
            />
          ))}
          <circle r="9" fill="#a43f3b" />
          <circle r="4" fill="#dad2ca" />
        </g>
      </defs>
      <g transform="translate(4 15) rotate(-6 380 183)">
        <ellipse
          cx="385"
          cy="263"
          rx="327"
          ry="23"
          fill="#000"
          opacity=".85"
          filter="url(#shadow)"
        />
        <path
          d="M88 162L88 123L112 121L125 164M137 156L134 125L149 122L165 160"
          fill="#27272d"
          stroke="#5b595c"
        />
        <path
          d="M50 122L159 102L179 108L180 119L66 142L49 137Z"
          fill="url(#metal)"
          stroke="#77757b"
        />
        <path d="M48 116L63 114L70 142L52 145Z" fill="url(#paint)" />
        <path
          d="M53 207L69 168Q77 156 125 150L206 140L270 92Q290 75 349 74Q398 73 432 100L494 136L573 145Q618 147 653 167L694 191L704 216L681 233L593 245L137 244L62 230Z"
          fill="url(#metal)"
          stroke="#9b9697"
          strokeWidth="1.5"
        />
        <path
          d="M218 140L276 97Q291 85 337 83L368 85L399 125L288 139Z"
          fill="url(#glass)"
          stroke="#beb9bb"
        />
        <path
          d="M379 88Q407 92 428 109L470 135L409 127Z"
          fill="url(#glass)"
          stroke="#88888c"
        />
        <path
          d="M259 98Q305 62 370 76Q404 76 433 99L421 100Q386 78 355 81L300 85Z"
          fill="url(#paint)"
        />
        <path
          d="M62 171L194 146L257 143L197 168L132 179L62 189Z"
          fill="url(#paint)"
        />
        <path
          d="M226 169L366 138L480 139L447 156L318 178L276 214L215 224Z"
          fill="url(#paint)"
        />
        <path
          d="M265 225L308 183L438 158L408 198L360 213Z"
          fill="#121317"
          stroke="#67636a"
        />
        <path
          d="M305 188L403 169L383 180L297 198ZM296 202L379 186L359 197L289 211Z"
          fill="#44454b"
        />
        <path
          d="M471 140L569 148Q628 152 660 180L600 167L502 160Z"
          fill="url(#paint)"
        />
        <path d="M582 159L638 170L656 181L610 176Z" fill="#e4f8ff" />
        <path d="M606 181L661 188L670 196L625 192Z" fill="#5f6066" />
        <path
          d="M54 213L105 218L211 221L265 224L369 211L476 206L607 203L701 201L706 222L674 232L583 244L138 247L58 234Z"
          fill="#16171b"
        />
        <path
          d="M56 233L226 239L393 227L503 218L692 219L709 223L669 239L163 253L50 242Z"
          fill="#2e3033"
          stroke="#6c6568"
        />
        <path
          d="M214 235L374 220L423 209L436 211L398 226L217 242Z"
          fill="#fa3844"
        />
        <use href="#wheel" transform="translate(157 209)" />
        <use href="#wheel" transform="translate(533 215) scale(1.05)" />
        <path
          d="M100 218Q95 155 148 151Q198 143 217 196L209 198Q197 156 157 156Q110 154 104 218ZM473 226Q464 163 516 154Q573 143 595 203L587 207Q571 158 532 157Q483 158 480 226Z"
          fill="url(#paint)"
          stroke="#f17877"
        />
        <path d="M221 147L253 138L278 138L274 146L230 154Z" fill="#e2e0dd" />
        <text
          x="335"
          y="157"
          transform="skewX(-12)"
          fontFamily="Arial"
          fontStyle="italic"
          fontWeight="900"
          fontSize="18"
          fill="white"
        >
          PC / AI
        </text>
        <path d="M644 201L683 199L694 208L658 211Z" fill="#08090b" />
      </g>
    </svg>
  );
}
export function Helmet({ i }: { i: number }) {
  return (
    <svg viewBox="0 0 120 95" aria-hidden="true">
      <path
        d="M20 69Q8 44 27 23Q48 1 79 14Q100 23 102 45L104 61L94 65L101 77L77 87L45 78Z"
        fill="#262932"
        stroke="#a7a9b0"
        strokeWidth="2"
      />
      <path
        d={
          [
            "M22 39L56 15L71 15L31 49Z",
            "M20 48L78 16L90 24L23 60Z",
            "M33 20L46 14L37 64L21 51Z",
            "M22 36L48 16L66 13L37 41L44 45L27 62Z",
          ][i % 4]
        }
        fill={colors[i % 4]}
      />
      <path
        d="M51 38Q74 28 100 34L105 50L68 57L55 51Z"
        fill="#0a1019"
        stroke="#8aa3b7"
      />
      <path d="M64 40L98 36L101 39L69 46Z" fill="#7895ac" />
      <path d="M58 63L88 57L99 74L79 79Z" fill={colors[i % 4]} />
      <circle cx="48" cy="44" r="4" fill="silver" />
    </svg>
  );
}
